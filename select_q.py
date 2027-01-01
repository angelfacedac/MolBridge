"""INV-005/OPT-002/2、3 · 训练单步反事实 Double DQN，或重评最佳在线网络。"""

from select_patterns import main as selection_main


def main(argv=None):
    selection_main(argv, double_dqn=True)


if __name__ == "__main__":
    main()
