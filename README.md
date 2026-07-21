# Forget Superresolution, Sample Adaptively (when Path Tracing)
[**Project website**](https://balint.io/fssa)<br/>
[Martin Bálint](https://orcid.org/0000-0001-6689-4770),
[Corentin Salaün](https://iribis.github.io/),
[Hans-Peter Seidel](https://orcid.org/0000-0002-1343-8613),
[Karol Myszkowski](https://orcid.org/0000-0002-8505-4141)<br/>

Preliminary code release accompanying our SIGGRAPH 2026 paper.

## Repo contents

You'll find the following components in this repo:

- Adaptive and uniform pipeline modules, including our complete loss implementation and adaptive sampling formulation, in `src/model`
- Gather-pyramidal filters in `src/filters`
- U-Net modules in `src/networks`
- Tone-mapping utilities, including our differentiable tone mapper, in `src/tonemap.py`

A standalone loss implementation is also available in our
[MILO Loss repository](https://github.com/balintio/milo-loss).

## Planned releases

We’re preparing further project resources for release in the coming months:

- Model weights and evaluation scripts
- Training dataset and a complete training script
- Overhauled [Noisebase](https://github.com/balintio/noisebase) v2!
    - A greatly simplified framework focused on loading and training with large datasets of rendered videos
    - Support for formats including PNG, EXR, and MP4
    - Improved intra-node parallelization
    - Unified data loaders for training and evaluation videos
- A PyTorch-based video-quality assessment framework for evaluating batches of
video outputs with multiple metrics through a single command

Watch this repo to be notified of updates!

## Citation

If you use this code in your research, please cite:

```bibtex
@article{balint2026fssa,
    author = {B{\'a}lint, Martin and Sala{\"u}n, Corentin and Seidel, Hans-Peter and Myszkowski, Karol},
    title = {Forget Superresolution, Sample Adaptively (when Path Tracing)},
    year = {2026},
    issue_date = {July 2026},
    publisher = {Association for Computing Machinery},
    address = {New York, NY, USA},
    volume = {45},
    number = {4},
    issn = {0730-0301},
    url = {https://doi.org/10.1145/3811377},
    doi = {10.1145/3811377},
    journal = {ACM Trans. Graph.},
    month = jul,
    articleno = {90},
    numpages = {19}
}
```