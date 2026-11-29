# 笔记

## 一、神经网络结构

### 1.1、 基于空间局部性的连接

#### 1.1.1、全连接

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - MLP

- pytorch实现：

  - ~~~python
    
    ~~~

#### 1.1.2、卷积连接（Convolutional Connection）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

  - 

#### 1.1.3、深度可分离卷积（Depthwise Separable Convolution）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

#### 1.1.4、空洞/膨胀卷积连接（Dilated / Atrous Convolution）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~



### 1.2、 跨层/跳跃连接（解决梯度消失）

#### 1.2.1、残差连接（Residual / Skip Connection）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

#### 1.2.2、密集连接（Dense Connection）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

  - 

#### 1.2.3、门控连接（Gated Connection）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~



### 1.3、基于图结构的连接（图神经网络）

#### 1.3.1、图连接（Graph Connection）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

#### 1.3.2、超图连接（Hypergraph Connection）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

###  1.4、 基于序列与时间依赖的连接（循环网络家族）

#### 1.4.1、循环连接（Recurrent Connection）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

#### 1.4.2、注意力机制连接（Attention Connection）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

#### 1.4.3、张量网络连接（Tensor Network）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  -  

- pytorch实现：

  - ~~~python
    
    
    ~~~

###  1.5、其他特殊连接

#### 1.5.1、1x1 卷积（Pointwise Convolution）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

#### 1.5.2、转置卷积（Transposed Convolution）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  - 

- pytorch实现：

  - ~~~python
    
    ~~~

#### 1.5.3、张量网络连接（Tensor Network）

- 结构：

- 示意图：

- 特点：

- 适用场景：

- 代表：

  -  

- pytorch实现：

  - ~~~python
    
    ~~~



### 1.5、汇总

| 名称 | 结构特点 | 适用场景 | 代表 | pytorch导包位置 |
| ---- | -------- | -------- | ---- | --------------- |
|      |          |          |      |                 |
|      |          |          |      |                 |
|      |          |          |      |                 |
|      |          |          |      |                 |



## 二、损失函数

### 2.1、回归任务（预测连续数值）

#### 2.1.1、均方误差（MSE, Mean Squared Error）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.1.1、平均绝对误差（MAE, Mean Absolute Error / L1 Loss）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.1.1、均方误差（MSE, Mean Squared Error）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.1.1、平滑 L1 损失（Huber Loss / Smooth L1 Loss）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.1.1、对数双曲余弦损失（Log-Cosh Loss）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

### 2.2、二分类任务（输出 0 或 1）

用于判断“是或否”、“真或假”。

#### 2.2.1、二元交叉熵（BCE, Binary Cross Entropy）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.2.2、Focal Loss（焦点损失）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

### 2.3、多分类任务（输出互斥的多个类别）

用于判断“是或否”、“真或假”。

#### 2.3.1、多分类交叉熵（Cross Entropy Loss / Softmax Loss）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.3.2、负对数似然损失（NLL Loss, Negative Log Likelihood）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

### 2.4、序列与生成任务（NLP、语音、生成模型）

用于判断“是或否”、“真或假”。

#### 2.4.1、KL 散度（KL Divergence）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.4.2、Wasserstein 距离（Wasserstein Loss / Earth Mover's Distance）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.4.3、CTC 损失（Connectionist Temporal Classification）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.4.4、语言模型损失（Perplexity / 交叉熵变体）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

### 2.5、多分类任务（输出互斥的多个类别）

用于判断“是或否”、“真或假”。

#### 2.5.1、多分类交叉熵（Cross Entropy Loss / Softmax Loss）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.5.2、负对数似然损失（NLL Loss, Negative Log Likelihood）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

### 2.6、度量学习与对比学习

用于判断“是或否”、“真或假”。

#### 2.6.1、对比损失（Contrastive Loss）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.6.2、三元组损失（Triplet Loss）

公式：

公式含义：

特点：

适用场景：

pytorch示例：

#### 2.6.3、InfoNCE Loss

公式：

公式含义：

特点：

适用场景：

pytorch示例：

### 2.7、汇总

| 损失函数 | 特点 | 适用场景 | pytorch导包位置 |
| -------- | ---- | -------- | --------------- |
|          |      |          |                 |
|          |      |          |                 |
|          |      |          |                 |
|          |      |          |                 |



## 