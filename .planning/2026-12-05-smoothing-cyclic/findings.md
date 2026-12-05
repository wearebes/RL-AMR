# 运行配置

- 正式训练已获用户批准，两组同时启动。
- 循环移位只用于训练集，232542 / 12000 / 6000。
- 对照上一轮，数据划分、模型、seed 42、batch 64、默认 Adam 和指数衰减、300 epoch 上限与 20 epoch 早停均一致。
- 前五分钟监控稳定性，其后等待训练正常完成。
C77F1D143055286E9338309ED8837DC8F8CE4B88A8DF3FDF241E4603BFEF369B E:\Research\RL-AMR\Smoothing\model.py
C9E690D8605B6BC4C825E15F04667B0B96FD0A0FCBFFD7058495DD3F96E8C3C1 E:\Research\RL-AMR\Smoothing\train.py
B67944A330610D4A8E00E4E09E4089360B45D396860A18AB974CA9FB3B478CDF E:\Research\RL-AMR\Smoothing\data\smoothing_data\triangular.npz
