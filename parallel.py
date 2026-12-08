import threading
from argparse import ArgumentParser
from os import system


if __name__ == '__main__':
    for j in range(1, 55, 18):
        processes = []
        for i in range(9):
            p = threading.Thread(target=system, args=(f"CUDA_VISIBLE_DEVICES=0 python3 main.py --subject {j+i}",))
            processes.append(p)
            p.start()
        for i in range(9, 18):
            p = threading.Thread(target=system, args=(f"CUDA_VISIBLE_DEVICES=1 python3 main.py --subject {j+i}",))
            processes.append(p)
            p.start()
        for p in processes:
            p.join()
