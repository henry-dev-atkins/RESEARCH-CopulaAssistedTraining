[CAT home](../../README.md) / [Experiment code](../README.md) / Figures

# Saved experiment figures

Start with a question and open a PDF. Each link points to a saved plot, so no Python environment or dataset is needed.

| Question | Figure | Experiment |
| --- | --- | --- |
| How does validation quality compare at the same cost? | [Linear MNIST](01_neural_compute/mnist_linear/01_quality_at_equal_cost.pdf) | [Notebook](../notebooks/use_cases/mnist/linear.ipynb) |
| Which backward operations can the model omit? | [MNIST ConvNet](01_neural_compute/mnist_convnet/05_closure_graph_omission.pdf) | [Notebook](../notebooks/use_cases/mnist_convnet.ipynb) |
| How much time does the implementation add? | [Fashion-MNIST MLP](01_neural_compute/fashion_mlp/04_implementation_and_overhead.pdf) | [Notebook](../notebooks/use_cases/fashion_mlp.ipynb) |
| How well can we predict held-out gradients? | [Gradient reconstruction](04_gradient_information/heldout_linear_mnist/01_dormant_gradient_reconstruction.pdf) | [Notebook](../notebooks/use_cases/heldout_linear_mnist.ipynb) |
| How does the distribution choice affect training? | [Student-t diagnostic](05_distribution_diagnostics/student_mnist49/01_non_gaussian_training_quality.pdf) | [Notebook](../notebooks/use_cases/student_mnist49.ipynb) |
| What if the budget measures data movement? | [MovieLens recommendation](03_embedding_resources/movielens_dlrm/01_recommendation_quality_at_equal_traffic.pdf) | [Notebook](../notebooks/use_cases/movielens_dlrm.ipynb) |

## Reading the axes

Choose one resource at a time. A training epoch counts passes over data, a FLOP estimate counts arithmetic, and elapsed seconds include costs that arithmetic can miss. For the same question on a CPU, open §4.1 of the [interactive walkthrough](../../basic_idea.html) locally.

Browse all six [vision experiment folders](01_neural_compute/) or the [embedding traffic figures](03_embedding_resources/movielens_dlrm/).

The [plot audit](_audit.json) records plotted values, groups, seeds and omissions. Its 64 figure records reference 61 distinct PDFs. Machine-specific project paths have been shortened to paths relative to `code/`. References under `outputs/` identify the original runs. Those raw directories are outside this snapshot.
