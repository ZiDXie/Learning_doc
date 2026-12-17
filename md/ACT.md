## CVAE:

条件变分自**编码器 **（CVAE）是一种**生成模型**，能够根据给定的条件信息（如标签、文本描述）生成符合特定要求的数据（如图像、文本）。

- 条件化思路：引入条件 $c$（如类别、文本特征），并将其注入编码器与解码器：
  - 编码器条件化：$\text{Encoder}(x, c) \to (\mu_z, \sigma_z)$，即 $q_\phi(z \mid x, c)$；
  - 解码器条件化：$\text{Decoder}(z, c) \to \hat{x}$，即使用 $p_\theta(x \mid z, c)$。
- 目标函数（条件 ELBO）：

  $$
  \mathcal{L}_{\text{CVAE}}(\theta, \phi) = \mathbb{E}_{q_\phi(z|x,c)}[\log p_\theta(x \mid z, c)] - \text{KL}(q_\phi(z \mid x, c) \parallel p(z \mid c))
  $$
- 效果：通过在生成阶段指定 $c$，即可按条件受控生成。

设生成模型为 $p_\theta(x \mid z,c)$，先验为 $p_\theta(z \mid c)$，变分分布为 $q_\phi(z \mid x,c)$。由

$$
p(x,z \mid c) = p(z \mid x,c)p(x \mid c)
$$

可得恒等式

$$
\log p(x \mid c) = \log \frac{p(x,z \mid c)}{p(z \mid x,c)}.
$$

两边对 $q_\phi(z \mid x,c)$ 积分，左边为

$$
\int q_\phi(z \mid x,c) \log p(x \mid c) \mathrm{d}z = \log p(x \mid c),
$$

右边为

$$
\int q_\phi(z \mid x,c) \log \frac{p(x,z \mid c)}{p(z \mid x,c)} \mathrm{d}z.
$$

在右侧加并减去同一项 $\int q_\phi(z \mid x,c) \log q_\phi(z \mid x,c) \mathrm{d}z$，得到

$$
\begin{aligned}
\log p(x \mid c) &= \int q_\phi(z \mid x,c) \log \frac{p(x,z \mid c)}{q_\phi(z \mid x,c)} \mathrm{d}z + \int q_\phi(z \mid x,c) \log \frac{q_\phi(z \mid x,c)}{p(z \mid x,c)} \mathrm{d}z \\
&= \underbrace{\int q_\phi(z \mid x,c) \log \frac{p(x,z \mid c)}{q_\phi(z \mid x,c)} \mathrm{d}z}_{\text{ELBO}(\theta, \phi; x,c)} + \underbrace{KL(q_\phi(z \mid x,c) \parallel p(z \mid x,c))}_{\ge 0}.
\end{aligned}
$$

由 $KL \ge 0$，得变分下界

$$
\log p(x \mid c) \ge \mathcal{L}_{\text{ELBO}}(\theta, \phi; x,c) = \int q_\phi(z \mid x,c) \log \frac{p(x,z \mid c)}{q_\phi(z \mid x,c)} \mathrm{d}z.
$$

将联合分布分解为

$$
p(x,z \mid c) = p_\theta(x \mid z,c)p_\theta(z \mid c),
$$

可将下界写成更常见的“重构项 - KL 项”形式：

$$
\begin{aligned}
\mathcal{L}_{\text{ELBO}}(\theta, \phi; x, c) &= \int q_\phi(z \mid x,c) \left[ \log p_\theta(x \mid z,c) + \log p_\theta(z \mid c) - \log q_\phi(z \mid x,c) \right] \mathrm{d}z \\
&= \mathbb{E}_{z \sim q_\phi(z \mid x,c)}[\log p_\theta(x \mid z,c)] - KL(q_\phi(z \mid x,c) \parallel p_\theta(z \mid c)).
\end{aligned}
$$

其中第一项为“重构项”，第二项为“正则项”（KL）。由于对给定的 $x,c$，$\log p(x \mid c)$ 与变分参数 $\phi$ 无关，因此最大化 $\mathcal{L}_{\text{ELBO}}$ 等价于最小化 $KL(q_\phi(z \mid x,c) \parallel p(z \mid x,c))$；在实践中通过同时优化 $\theta, \phi$ 来最大化该下界。

### 极大似然

对比 VAE 与 CVAE 的目标函数（最大化 ELBO 以近似最大化对数似然）：

CVAE：

$$
\log p_\theta(x \mid c) \ge \underbrace{\mathbb{E}_{q_\phi(z|x,c)}[\log p_\theta(x \mid z,c)]}_{\text{重构项 ①}} - \underbrace{\text{KL}(q_\phi(z \mid x,c) \parallel p(z \mid c))}_{\text{正则项 ②}}
$$

VAE：

$$
\log p_\theta(x) \ge \underbrace{\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x \mid z)]}_{\text{重构项 ①}} - \underbrace{\text{KL}(q_\phi(z \mid x) \parallel p(z))}_{\text{正则项 ②}}
$$

假设 $q_\phi(z \mid x,c)$ 与 $q_\phi(z \mid x)$ 为高斯分布；在 CVAE 中，推断网络 $q_\phi(z \mid x,c)$ 相比 VAE 额外接收条件 $c$ 作为输入。

设 $p(z) = \mathcal{N}(0,I)$，并取 $p(z \mid c) = p(z) = \mathcal{N}(0,I)$。

假设 $z$ 与 $c$ 独立，则有 $p(z \mid c) = p(z)$；若再设 $p(z) = \mathcal{N}(0,I)$，则 $p(z \mid c) = \mathcal{N}(0,I)$。

## Action Chunking

将单独的动作组合在一起并作为一个整体执行，从而使其在存储和执行时更加高效。
