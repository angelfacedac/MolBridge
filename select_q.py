"""INV-005/OPT-002/2～4 · 训练 Double DQN 或全量单步 Q 网络，或重评最佳权重。"""

from select_patterns import main as selection_main


def main(argv=None):
    selection_main(argv, q_network=True)


if __name__ == "__main__":
    main()
