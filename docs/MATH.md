# Mathematical foundations, and where each equation lives in the code

Notation: batch size $B$, number of features $F$, number of classes $C$, window length $T$, layer widths $d_l$.
Vectors are rows (NumPy/PyTorch convention), so a dense layer is $Z = XW + b$.

## 1. Tensors, broadcasting, inner products, reshaping, SVD (`fundamentals/tensor_sandbox.py`)
* A flow is a rank-1 tensor $x \in \mathbb{R}^{F}$ (here $F = 84$ after preprocessing). A mini-batch is rank 2, $X \in \mathbb{R}^{B\times F}$. A batch of host windows is rank 3, $\mathcal{X} \in \mathbb{R}^{B\times T\times F}$ (`sequences/builder.py`).
* **Broadcasting:** standardisation $Z = (X - \mu)/\sigma$ combines shapes $(B,F)$ and $(F,)$. NumPy virtually repeats $\mu$ over the batch axis (`data/preprocess.py::FlowPreprocessor.transform`).
* **Inner product:** $\langle x, y\rangle = \sum_i x_i y_i$. Every neuron computes $w^\top x + b$, and the cosine Gram matrix $G = \hat X \hat X^\top$ compares flows (`demo_inner_products`).
* **Reshaping:** a flow becomes a 1-channel signal $(B, 1, F)$ for `Conv1d` (`flow_models.CNN1D.feature_maps`: `x.unsqueeze(1)`) or a $(1, \lceil\sqrt F\rceil, \lceil\sqrt F\rceil)$ image for the 2-D illustration.
* **SVD:** $X_c = U \Sigma V^\top$. The rank-$k$ approximation $X_k = U_k\Sigma_k V_k^\top$ minimises $\|X_c - X_k\|_F$ (Eckart–Young), and the energy captured is $\sum_{i\le k}\sigma_i^2 / \sum_i \sigma_i^2$. On CIC-IDS2017, 14 of 84 directions hold 95 % of the energy (`experiments/fundamentals/results.json`).
* **Numerical gradient check** (`fundamentals/gradcheck.py`): $\frac{\partial L}{\partial\theta_i} \approx \frac{L(\theta+h e_i)-L(\theta-h e_i)}{2h}$, error $O(h^2)$. Relative error $\frac{|g_a-g_n|}{\max(|g_a|+|g_n|,\epsilon)} < 10^{-5}$ passes. Too small an $h$ amplifies floating-point cancellation, which the $h$-sweep figure shows.

## 2. Neurons (`fundamentals/neurons.py`, `fundamentals/activations.py`)
* **McCulloch–Pitts (1943):** $y = \mathbb{1}[\sum_i w_i x_i \ge \theta]$, with binary inputs and absolutely inhibitory inputs. AND: $w=(1,1), \theta=2$. OR: $\theta=1$. XOR is impossible for one unit because its classes are not linearly separable. `mp_rule_detector` shows that a threshold unit *is* a signature rule.
* **Sigmoid neuron:** $\hat y = \sigma(w^\top x+b)$, $\sigma(z)=1/(1+e^{-z})$, with binary cross-entropy $L = -[y\log\hat y + (1-y)\log(1-\hat y)]$. Because $\sigma' = \sigma(1-\sigma)$, the gradient simplifies to $\partial L/\partial z = \hat y - y$, so $\nabla_w L = (\hat y - y)x$.
* **Activations and derivatives:** step ($f'=0$ a.e., so it cannot be trained by gradient descent), sigmoid ($\sigma(1-\sigma)\le 0.25$, saturates), tanh ($1-\tanh^2$, zero-centred, $\le 1$), ReLU ($\mathbb{1}[z>0]$, no saturation for $z>0$). Compared empirically in `activation_comparison`.

## 3. Multilayer network: forward and backward (`fundamentals/mlp_numpy.py`)
Forward, for $l = 1..L$: $Z^{(l)} = A^{(l-1)}W^{(l)} + b^{(l)}$ and $A^{(l)} = g(Z^{(l)})$. The output is $P = \mathrm{softmax}(Z^{(L)})$ with $P_{ic} = e^{Z_{ic}}/\sum_k e^{Z_{ik}}$, computed after subtracting the row maximum for numerical stability.
Loss (cross-entropy + L2): $L = -\frac1B\sum_i \log P_{i,y_i} + \frac{\lambda}{2}\sum_l\|W^{(l)}\|_F^2$.
Backward (chain rule):
$$\delta^{(L)} = \tfrac1B(P - Y),\quad \nabla_{W^{(l)}} = A^{(l-1)\top}\delta^{(l)} + \lambda W^{(l)},\quad \nabla_{b^{(l)}} = \textstyle\sum_i \delta^{(l)}_i,\quad \delta^{(l-1)} = (\delta^{(l)} W^{(l)\top})\odot g'(Z^{(l-1)})$$
Shapes: $\delta^{(l)}\in\mathbb R^{B\times d_l}$, $\nabla_{W^{(l)}}\in\mathbb R^{d_{l-1}\times d_l}$, always the same shape as the parameter.
* **Inverted dropout:** $A \leftarrow A\odot M/(1-p)$ with $M_{ij}\sim\text{Bernoulli}(1-p)$. The backward pass multiplies by the same mask.
* **Batch normalisation:** $\hat z = (z-\mu_B)/\sqrt{\sigma_B^2+\epsilon}$, $z' = \gamma\hat z+\beta$. Its backward pass, implemented in closed form, is
  $\frac{\partial L}{\partial z} = \frac{1}{B\sqrt{\sigma^2_B+\epsilon}}\big(B\,g - \sum g - \hat z \sum g\hat z\big)$ with $g = \gamma\,\partial L/\partial z'$.
  A bias placed before BN has exactly zero gradient, because BN removes the mean. The gradient check therefore uses an absolute-error floor for it.
* **Parameters vs hyper-parameters:** `NumpyMLP.parameter_summary()` lists learned tensors (W, b, γ, β) separately from experimenter choices (layer sizes, activation, init, λ, dropout, BN, seed).

## 4. Optimisation (`fundamentals/optimizers.py`, `training/engine.py`)
* Batch GD uses $g$ over the full training set; SGD uses a mini-batch estimate. Both apply $\theta\leftarrow\theta-\eta g$.
* Momentum: $v\leftarrow\mu v-\eta g(\theta)$, then $\theta\leftarrow\theta+v$. This accumulates velocity along consistent directions and damps oscillation.
* Nesterov: $v\leftarrow\mu v-\eta g(\theta+\mu v)$, i.e. the gradient is taken at the look-ahead point. Implemented as $\theta \mathrel{+}= -\mu v_{prev} + (1+\mu)v$.
* AdamW (production training): $m_t=\beta_1m+(1-\beta_1)g$, $v_t=\beta_2v+(1-\beta_2)g^2$, $\theta\leftarrow\theta-\eta\,\hat m/(\sqrt{\hat v}+\epsilon) - \eta\lambda\theta$ (decoupled weight decay).
* **Initialisation:** all-zero weights make every hidden unit identical (symmetry is never broken), and the zero-init ablation stays at chance level. Xavier uses $\mathrm{Var}(W)=2/(d_{in}+d_{out})$. He uses $2/d_{in}$, which preserves activation variance through ReLU.
* Learning rate, batch size and epochs are hyper-parameters. Early stopping on validation macro-F1 and `ReduceLROnPlateau` halve $\eta$ when validation stalls.

## 5. Class imbalance and losses (`training/engine.py::class_weights`, `models/flow_models.py::FocalLoss`)
* Weighted cross-entropy: $L=-\frac1B\sum_i w_{y_i}\log p_{i,y_i}$ with $w_c\propto 1/\sqrt{n_c}$ (default) or $1/n_c$, rescaled so that $\sum_c w_c n_c = \sum_c n_c$.
* Focal loss (RetinaNet): $\mathrm{FL}=-w_{y}(1-p_y)^\gamma\log p_y$, $\gamma=2$. Easy, confident examples, mostly benign, contribute almost nothing.

## 6. Convolution (`models/flow_models.py`)
* 1-D: $y[c,t]=b_c+\sum_{c'}\sum_{k} w[c,c',k]\,x[c',t+k-\lfloor K/2\rfloor]$, then BatchNorm, ReLU and MaxPool(2), which halves the length. Shapes: $(B,1,84)\to(B,32,84)\to(B,32,42)\to(B,64,42)\to$ global max+mean pool $(B,128)\to(B,C)$. The axis $t$ is the **feature index**, not time (see the report's caveat and the permutation ablation).
* ResNet block: $y = \mathrm{ReLU}(x + F(x))$. The identity path gives $\partial y/\partial x = I + \partial F/\partial x$, so gradients survive depth.
* Inception module: parallel $1\times1$, $3$, $5$ kernels plus pooling, concatenated along channels. This gives a multi-scale receptive field.
* 2-D / 3-D (illustrations in `scripts/run_explainability.py`): $y[i,j]=\sum_{u,v}w[u,v]\,x[i+u,j+v]$ over a (time × feature) host window, and $y[d,i,j]=\sum w[a,u,v]\,x[d+a,i+u,j+v]$ over a stack of consecutive windows.

## 7. Recurrent models (`models/sequence_models.py`)
* Vanilla RNN: $h_t=\tanh(W_x x_t+W_h h_{t-1}+b)$. Backpropagation through time multiplies Jacobians $\prod_t \mathrm{diag}(1-h_t^2)W_h$, which vanish or explode over long $T$.
* LSTM:
  $i_t=\sigma(W_ix_t+U_ih_{t-1}+b_i)$, $f_t=\sigma(W_fx_t+U_fh_{t-1}+b_f)$, $o_t=\sigma(W_ox_t+U_oh_{t-1}+b_o)$, $g_t=\tanh(W_gx_t+U_gh_{t-1}+b_g)$,
  $c_t=f_t\odot c_{t-1}+i_t\odot g_t$, $h_t=o_t\odot\tanh(c_t)$.
  The additive cell path means $\partial c_t/\partial c_{t-1}=f_t$, a learned gate rather than a repeated matrix product.
* GRU (comparison): an update gate and a reset gate, with no separate cell state.
* Padding and masking: windows shorter than $T$ are zero-padded with a boolean mask. `pack_padded_sequence` makes the RNN skip padded steps, attention scores of padded steps are set to $-10^4$ before the softmax, and the per-step loss is $\sum_t m_t\ell_t/\sum_t m_t$.
* Attention pooling: $\alpha_t=\mathrm{softmax}_t(v^\top\tanh(Wh_t))$, $s=\sum_t\alpha_t h_t$, giving a window logit $= Us$.
* Transformer: $\mathrm{Attn}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k}+M)V$, with a causal mask $M_{ij}=-\infty$ for $j>i$ so each flow only attends to the past. Sinusoidal positional encoding is used.
* Joint objective: $L = \mathrm{CE}(\text{window}) + \frac{1}{\sum m}\sum_t m_t\,\mathrm{CE}(\text{step}_t)$.

## 8. Generative models (`models/generative.py`)
* **VAE:** encoder $q_\phi(z|x)=\mathcal N(\mu,\mathrm{diag}\,\sigma^2)$. Re-parameterisation $z=\mu+\sigma\odot\epsilon$ makes sampling differentiable. ELBO: $\log p(x)\ge \mathbb E_q[\log p_\theta(x|z)] - \mathrm{KL}(q\|\mathcal N(0,I))$, with $\mathrm{KL}=-\tfrac12\sum_j(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2)$. Trained on benign flows only; the anomaly score is $\|x-\hat x\|^2/F$ and the threshold is the 99th percentile on benign validation flows (target FPR 1 %).
* **WGAN-GP:** the critic estimates the Wasserstein-1 distance $W(P_r,P_g)=\sup_{\|D\|_L\le1}\mathbb E_{P_r}D-\mathbb E_{P_g}D$. The Lipschitz constraint is enforced by the gradient penalty $\lambda\,\mathbb E_{\hat x}(\|\nabla_{\hat x}D(\hat x)\|_2-1)^2$ on interpolates $\hat x=\epsilon x_r+(1-\epsilon)x_g$. Both networks are conditioned on a one-hot class vector.

## 9. Learning rules and energy models (`fundamentals/learning_rules.py`, `fundamentals/energy.py`)
* Hebb: $\Delta w=\eta yx$, with $y=w^\top x$. Then $\mathbb E[\Delta w]=\eta Cw$, so $\|w\|$ grows exponentially along the top eigenvector of the covariance $C$.
* Oja: $\Delta w=\eta y(x-yw)$. The decay term normalises: $w\to\pm e_1$ with $\|w\|=1$. Verified on flows: cosine 0.991 with the SVD principal component.
* Competitive (winner-take-all): $k^*=\arg\min_k\|x-w_k\|$, then $\Delta w_{k^*}=\eta(x-w_{k^*})$.
* Perceptron: $\Delta w=\eta(t-\mathrm{step}(w^\top x))x$. Delta / LMS: $\Delta w=\eta(t-w^\top x)x$, gradient descent on squared error.
* RBM: $E(v,h)=-a^\top v-b^\top h-v^\top Wh$. Contrastive divergence approximates $\nabla_W\log p(v)=\langle vh^\top\rangle_{data}-\langle vh^\top\rangle_{model}$. Free energy $F(v)=-a^\top v-\sum_j\log(1+e^{b_j+v^\top W_{:j}})$ is the anomaly score.
* Hopfield: $E(s)=-\tfrac12 s^\top Ws$. Asynchronous sign updates never increase $E$, so recall descends to a stored attractor.

## 10. Metrics (`evaluation/metrics.py`, `evaluation/segmentation.py`)
Precision $=TP/(TP+FP)$, recall / detection rate $=TP/(TP+FN)$, $F_1=2PR/(P+R)$. Macro-F1 averages over classes, so every class counts equally. Weighted-F1 weights classes by support. FPR $=FP/(FP+TN)$, FNR $=1-$DR. AUROC $=P(s(x^+)>s(x^-))$. PR-AUC is average precision. Operating points: the threshold $\tau$ is set to the $(1-\alpha)$ quantile of *validation* benign scores and then applied to test. Segmentation IoU per class is $|T\cap P|/|T\cup P|$ over flows. Instance detection matches predicted and ground-truth episodes when their temporal IoU on the flow-index interval is at least 0.5.

## 11. Integrated Gradients (`explainability/explain.py`)
$\mathrm{IG}_i(x)=(x_i-x'_i)\int_0^1\frac{\partial F_c(x'+\alpha(x-x'))}{\partial x_i}d\alpha$, approximated by an $m$-step Riemann sum. Completeness: $\sum_i\mathrm{IG}_i = F_c(x)-F_c(x')$ (unit-tested). The baseline $x'$ is the median benign training flow.
