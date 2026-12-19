[CAT home](../../README.md) / [Experiment code](../README.md) / Notebooks

# Experiment notebooks

For the introductory example, use the [executed digits notebook](../basic_idea.ipynb) or open the [HTML walkthrough](../../basic_idea.html) locally. The notebooks below use the experiment runner and list their own configuration files. A notebook in this index describes a study. Follow the [figure guide](../plots/) to find saved outputs.

## Follow one question

| Question | Start here |
| --- | --- |
| Can we recover gradients held out from the fit? | [Linear MNIST reconstruction](use_cases/heldout_linear_mnist.ipynb) |
| Which gradient computations can we skip? | [Masking after backpropagation](diagnostics/mask_after_backward.ipynb) · [Graph dependencies](use_cases/graph_closed_16expert.ipynb) |
| Does a history of exact gradients help? | [Temporal estimation](studies/temporal_fill.ipynb) |
| How does the assumed distribution matter? | [Student-t on MNIST](use_cases/student_mnist49.ipynb) · [Heavy tails](use_cases/synthetic_heavy_tail_copula.ipynb) · [Eight-dimensional vine](use_cases/vine_d8_synthetic.ipynb) |
| What changes in controlled gradient experiments? | [Quadratic objective](use_cases/synthetic_gradient_quadratic.ipynb) · [Toeplitz covariance](use_cases/synthetic_gradient_toeplitz.ipynb) · [Variance](use_cases/synthetic_gradient_variance.ipynb) |

## Browse by workload

| Family | Notebooks |
| --- | --- |
| MNIST | [Linear](use_cases/mnist/linear.ipynb) · [MLP](use_cases/mnist_mlp.ipynb) · [ConvNet](use_cases/mnist_convnet.ipynb) |
| Fashion-MNIST | [Linear](use_cases/fashion_linear.ipynb) · [MLP](use_cases/fashion_mlp.ipynb) · [ConvNet](use_cases/fashion_convnet.ipynb) |
| CIFAR-10 | [ResNet-18](use_cases/cifar10_resnet18.ipynb) · [Loss sampling](use_cases/cifar10_loss_sampling.ipynb) · [Distillation](use_cases/cifar10_kd.ipynb) · [Federated](use_cases/federated_cifar10_resnet18.ipynb) |
| WikiText-2 | [Transformer](use_cases/transformer_wikitext2.ipynb) · [Mixture of experts](use_cases/moe_wikitext2.ipynb) |
| BERT on GLUE | [Full model](use_cases/bert_glue_full.ipynb) · [Houlsby adapters](use_cases/bert_glue_houlsby_peft.ipynb) |
| MovieLens | [Recommendation and embedding traffic](use_cases/movielens_dlrm.ipynb) |
| Variational quantum circuits | [Parameter shift](use_cases/quantum_vqc.ipynb) · [Vine model](use_cases/quantum_vqc_vine_252.ipynb) · [Synthetic binary task](use_cases/synthetic_binary_vqc120.ipynb) |

For the separate GPT study on WikiText-2, go to [nanochat](../../nanochat/).

## Check the environment

See the [reproduction guide](../reproduction.md), [minimal workflow](diagnostics/minimal_end_to_end.ipynb) and [profiler inputs](diagnostics/profiler_qualification.ipynb).
