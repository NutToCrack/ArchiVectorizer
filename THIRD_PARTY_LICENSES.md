# Third-party code and models

## Real-ESRGAN (BSD 3-Clause)

`archivectorizer/vec_pre.py` contains a reimplementation of the compact
VGG-style super-resolution network (`SRVGGNetCompact`) from
[xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), and loads its
released weights (`realesr-animevideov3.pth`, `realesr-general-x4v3.pth`).
Those two weight files are not part of this repository; unchanged copies are
attached to this project's releases, under the licence below, so that an
installed copy can fetch them without a second source. They were published at
Real-ESRGAN release v0.2.5.0.

> Copyright (c) 2021, Xintao Wang
> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are met:
>
> 1. Redistributions of source code must retain the above copyright notice,
>    this list of conditions and the following disclaimer.
>
> 2. Redistributions in binary form must reproduce the above copyright notice,
>    this list of conditions and the following disclaimer in the documentation
>    and/or other materials provided with the distribution.
>
> 3. Neither the name of the copyright holder nor the names of its
>    contributors may be used to endorse or promote products derived from this
>    software without specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
> AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
> IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
> ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
> LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
> CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
> SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
> INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
> CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
> ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
> POSSIBILITY OF SUCH DAMAGE.

## Models and libraries used at run time (installed separately)

- **EasyOCR** (Apache License 2.0) — text detection and recognition.
- **OWLv2** (`google/owlv2-base-patch16-ensemble`, Apache License 2.0), via the
  **transformers** library (Apache License 2.0) — entourage detection.
- **PyTorch, OpenCV, scikit-image, SciPy, ezdxf** — under their own licenses.

Training datasets are not part of this repository and keep their own licenses;
trained checkpoints are not distributed here. Provenance of the checkpoints
this project trains: the default lineage (`checkpoints_fill` and its parents)
uses only the procedural generators in this repository. FloorPlanCAD and
ArchCAD-400K (both CC BY-NC) were used only in experimental checkpoints that
are never distributed and only for benchmark evaluation. AEC-Bench
(github.com/nomic-ai/aec-bench, Apache License 2.0) is the one external
source used to fine-tune distributable weights.
