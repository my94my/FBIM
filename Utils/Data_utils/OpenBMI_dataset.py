import os
from operator import floordiv
import mne
import numpy as np
# import pandas as pd
import torch
from scipy import io
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

from Models.interpretable_diffusion.model_utils import normalize_to_neg_one_to_one, unnormalize_to_zero_to_one
from Utils.masking_utils import noise_mask


class OpenBMIDataset(Dataset):
    def __init__(
            self,
            name,
            data_root,
            subject,
            window,
            output_dir=None,
            aug_times=1,
            # save2npy=False,
            neg_one_to_one=True,
            seed=114514,
            period='train',
            predict_length=None,
            missing_ratio=None,
            style='separate',
            distribution='geometric',
            mean_mask_length=3
    ):
        super(OpenBMIDataset, self).__init__()
        assert period in ['train', 'test'], 'period must be train or test.'
        self.data_root, self.subject, self.period, self.window = data_root, subject, period, window
        self.name, self.pred_len, self.missing_ratio = name, predict_length, missing_ratio
        self.style, self.distribution, self.mean_mask_length = style, distribution, mean_mask_length
        self.masking = None
        self.auto_norm = neg_one_to_one
        self.rawdata, self.cleandata = self.read_data()
        print(self.rawdata.shape, self.cleandata.shape)
        if period == 'train':
            assert ~(predict_length is not None or missing_ratio is not None), ''
            self.rawdata = self.data_augmentation(self.rawdata, window, aug_times)
            self.cleandata = self.data_augmentation(self.cleandata, window, aug_times)
        print(self.rawdata.shape, self.cleandata.shape)
        # self.data = self.__normalize(self.rawdata)
        # train, inference = self.__getsamples(self.data, proportion, seed)

        # self.samples = rawdata, cleandata if period == 'train' else inference
        if period == 'test':
            if missing_ratio is not None:
                print('masling')
                self.masking = self.get_mask(self.rawdata, missing_ratio, mean_mask_length, style, distribution, seed)
            elif predict_length is not None:
                masks = np.ones(self.rawdata.shape)
                masks[:, -predict_length:, :] = 0
                self.masking = masks.astype(bool)
            else:
                raise NotImplementedError()
        self.sample_num = self.rawdata.shape[0]

    # def normalize(self, sq):
    #     d = sq.reshape(-1, self.var_num)
    #     d = self.scaler.transform(d)
    #     if self.auto_norm:
    #         d = normalize_to_neg_one_to_one(d)
    #     return d.reshape(-1, self.window, self.var_num)
    #
    # def unnormalize(self, sq):
    #     d = self.__unnormalize(sq.reshape(-1, self.var_num))
    #     return d.reshape(-1, self.window, self.var_num)
    #
    # def __normalize(self, rawdata):
    #     data = self.scaler.transform(rawdata)
    #     if self.auto_norm:
    #         data = normalize_to_neg_one_to_one(data)
    #     return data
    #
    # def __unnormalize(self, data):
    #     if self.auto_norm:
    #         data = unnormalize_to_zero_to_one(data)
    #     x = data
    #     return self.scaler.inverse_transform(x)

    @staticmethod
    def divide(data, ratio, seed=2023):
        size = data.shape[0]
        # Store the state of the RNG to restore later.
        st0 = np.random.get_state()
        np.random.seed(seed)

        regular_train_num = int(np.ceil(size * ratio))
        id_rdm = np.random.permutation(size)
        # id_rdm = np.arange(size)
        regular_train_id = id_rdm[:regular_train_num]
        irregular_train_id = id_rdm[regular_train_num:]

        regular_data = data[regular_train_id, :]
        irregular_data = data[irregular_train_id, :]

        # Restore RNG.
        np.random.set_state(st0)
        return regular_data, irregular_data

    def read_data(self):
        if self.period == 'train':
            orig_s1 = np.load(f'{self.data_root}/{self.subject:02}S01E_orig.npy')
            clean_s1 = np.load(f'{self.data_root}/{self.subject:02}S01E_orig.npy')
            orig_s2 = np.load(f'{self.data_root}/{self.subject:02}S02E_orig.npy')
            clean_s2 = np.load(f'{self.data_root}/{self.subject:02}S02E_orig.npy')

            orig_s1 = mne.filter.resample(orig_s1, down=4.0)
            clean_s1 = mne.filter.resample(clean_s1, down=4.0)
            orig_s2 = mne.filter.resample(orig_s2, down=4.0)
            clean_s2 = mne.filter.resample(clean_s2, down=4.0)

            orig_eeg = np.concatenate((orig_s1, orig_s2), axis=0)
            clean_eeg = np.concatenate((clean_s1, clean_s2), axis=0)
            return orig_eeg, clean_eeg
        else:
            orig_s1 = np.load(f'{self.data_root}/{self.subject:02}S01T_orig.npy')
            clean_s1 = np.load(f'{self.data_root}/{self.subject:02}S01T_clean.npy')
            orig_s2 = np.load(f'{self.data_root}/{self.subject:02}S02T_orig.npy')
            clean_s2 = np.load(f'{self.data_root}/{self.subject:02}S02T_clean.npy')

            orig_s1 = mne.filter.resample(orig_s1, down=4.0)
            clean_s1 = mne.filter.resample(clean_s1, down=4.0)
            orig_s2 = mne.filter.resample(orig_s2, down=4.0)
            clean_s2 = mne.filter.resample(clean_s2, down=4.0)

            orig_eeg = np.concatenate((orig_s1, orig_s2), axis=0)
            clean_eeg = np.concatenate((clean_s1, clean_s2), axis=0)
            return orig_eeg, clean_eeg
            # return orig_eeg[..., :self.window], clean_eeg[..., :self.window],
        # scaler = MinMaxScaler()
        # scaler = scaler.fit(data)

    @staticmethod
    def get_mask(data, missing_ratio, mean_mask_length, style, distribution, seed=2023):
        masks = np.ones_like(data)
        # Store the state of the RNG to restore later.
        st0 = np.random.get_state()
        np.random.seed(seed)

        for idx in range(data.shape[0]):
            x = data[idx, :, :]  # (seq_length, feat_dim) array
            mask = noise_mask(x, missing_ratio, mean_mask_length, style, distribution)  # (seq_length, feat_dim) boolean array
            masks[idx, :, :] = mask

        # if self.save2npy:
        #     np.save(os.path.join(self.dir, f"{self.name}_masking_{self.window}.npy"), masks)

        # Restore RNG.
        np.random.set_state(st0)
        return masks.astype(bool)

    @staticmethod
    def data_augmentation(data, window, aug_times):
        if aug_times == 1:
            return data
        N, C, L = data.shape
        L -= window
        assert L > aug_times
        x = np.zeros((N * aug_times, C, window))
        step = L // aug_times
        for i in range(0, aug_times):
            start = i * step
            x[i*N:(i+1)*N, :, :] = data[:, :, start:start+window]
        return x


    def __getitem__(self, ind):
        if self.period == 'test':
            x = self.rawdata[ind, :, :]  # (seq_length, feat_dim) array
            # y = self.cleandata[ind, :, :]  # (seq_length, feat_dim) array
            m = self.masking[ind, :, :]  # (seq_length, feat_dim) boolean array
            return torch.from_numpy(x).float(), torch.from_numpy(m)
        else:
            x = self.rawdata[ind, :, :]  # (seq_length, feat_dim) array
            y = self.cleandata[ind, :, :]  # (seq_length, feat_dim) array
            return torch.from_numpy(x).float(), torch.from_numpy(y).float()

    def __len__(self):
        return self.sample_num
