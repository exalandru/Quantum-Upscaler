# Upscaler third-party notices

Upscaler installs model weights through the shared Quantum model store (the Quantum Suite catalogue); it bundles only the SeedVR2
positive text embedding. The weights stay under their own licences.

## SeedVR2 (3B, 7B, 7B sharp) — Apache License 2.0

- Model: SeedVR2, Copyright (c) 2025 ByteDance Ltd. and/or its affiliates (ByteDance Seed, https://github.com/ByteDance-Seed/SeedVR,
  paper arXiv:2506.05301). Licensed under the Apache License, Version 2.0.
- Official checkpoints: Hugging Face repositories ByteDance-Seed/SeedVR2-3B (revision 37255ff8cccfb01071b87f635a5948ca8d53117c:
  `seedvr2_ema_3b.pth`, `ema_vae.pth`, `pos_emb.pt`) and ByteDance-Seed/SeedVR2-7B
  (revision eb0c4281d41ba3767d4f14370f0e37e9e9180c16: `seedvr2_ema_7b.pth`, `seedvr2_ema_7b_sharp.pth`).
- Installed from the Quantum Suite MLX conversions (catalogue models `seedvr2-3b`, `seedvr2-7b`, `seedvr2-7b-sharp`, variants q8,
  q6 and q4; each manifest records its source checkpoint, revision and the SHA-256 of every file).
  Changes (Apache-2.0 section 4): the DiT block Linear weights are quantised to MLX affine 8-, 6- or 4-bit with group
  size 64, the other DiT tensors are stored as bfloat16; the VAE is stored as float16. No training or fine-tuning.
- Bundled with Upscaler: `text_pos.safetensors`, the official positive text embedding (`pos_emb.pt` above), stored unchanged as
  bfloat16 safetensors (tensor `emb`).

## Real-ESRGAN realesr-general-x4v3 (Hone 1.0) — BSD 3-Clause License

- Model: Real-ESRGAN, Copyright (c) 2021, Xintao Wang. https://github.com/xinntao/Real-ESRGAN
- Weights: MLX fp16 conversions published in the Quantum Suite catalogue: `realesr-general-x4v3` and
  `realesr-general-wdn-x4v3` (variant native, one `model/model.safetensors` each).

```
BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## VOSR 2.0 (image mode) — Apache License 2.0

- **Copyright**: the VOSR authors (repository cswry/VOSR).
- **Use**: generative one-step super-resolution for stills. Weights from Hugging Face `CSWRY/VOSR` @ revision
  `f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3`, republished unmodified in layout by the `quantum-suite` organisation and
  installed through the shared model store. The Swift port is in `src/engine/Sources/VOSRMLX`; the reference code
  (`cswry/VOSR` @ `516f292b99cf23c76fdc33351e86dc4f97711fe8`) is not shipped.
- https://github.com/cswry/VOSR

## Qwen-Image 2D VAE (part of VOSR 2.0) — Apache License 2.0

- **Copyright**: the Qwen team (Alibaba).
- **Use**: VOSR's VAE (`Qwen-Image-vae-2d`, from the `CSWRY/VOSR` weights repo), ported to Swift in `VOSRMLX`.
- https://huggingface.co/Qwen

## DINOv2 (part of VOSR 2.0) — Apache License 2.0

- **Copyright**: Meta AI (repository facebookresearch/dinov2).
- **Use**: VOSR conditioning; the official `dinov2_vitl14_pretrain.pth` weights converted to safetensors. Swift port in
  `src/engine/Sources/VOSRMLX/DINOv2.swift`.
- https://github.com/facebookresearch/dinov2

## DRCT (architecture) — MIT License

- **Copyright**: Copyright (c) 2024 Chia-Ming Lee (repository ming053l/DRCT).
- **Use**: the DRCT-L architecture ported to Swift (`src/engine/Sources/DRCTMLX`). Upstream code is not shipped.
- https://github.com/ming053l/DRCT

```
MIT License

Copyright (c) 2024 Chia-Ming Lee

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 4xNomos2_hq_drct-l weights (image mode) — CC-BY-4.0, attribution required

- **Use**: the faithful ×4 super-resolution weights (`Phips/4xNomos2_hq_drct-l` @
  `b2a537e13edc4c1108506df04ee0807ffc927d74`, file `4xNomos2_hq_drct-l.safetensors`), installed through the shared
  model store from the `quantum-suite` organisation.
- **Attribution**: "4xNomos2_hq_drct-l" by Philip Hofmann (Phhofm), https://huggingface.co/Phips/4xNomos2_hq_drct-l,
  licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: converted from fp32 to fp16;
  tensor names, shapes and values (apart from the rounding) unchanged.

## Photo networks (stills: photos, x2 / x4)

Each network below is a conversion of the author's checkpoint to MLX safetensors (format and tensor layout changed, values
unchanged apart from the stated precision; no retraining). Installed through the shared model store. The architecture code is
not shipped. No upstream author endorses Upscaler or the converted files.

### 4xRealWebPhoto_v4_drct-l (DRCT-L RealWebPhoto v4) — CC BY 4.0, attribution required

- Author: Philip Hofmann (Phhofm), 4xRealWebPhoto_v4_drct-l. Source: https://github.com/Phhofm/models (release
  `4xRealWebPhoto_v4_drct-l`, file `4xRealWebPhoto_v4_drct-l.pth`; repository commit 43a9792f0b7fda901216fbcceb925af9885eafbd).
- Architecture: DRCT (see "DRCT (architecture)" above, MIT).
- Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/legalcode. The release text reads "License: CC-BY-0.4",
  which is not an existing licence; it is read as the author's typo for CC-BY-4.0 (same author and series).
- Attribution: "4xRealWebPhoto_v4_drct-l" by Philip Hofmann (Phhofm), https://github.com/Phhofm/models, licensed under CC BY 4.0.
  Changes: converted to MLX safetensors.
- Caveat: the repository has no licence file; the training data and the pretrained starting point are not established.

### 4xRealWebPhoto_v4_dat2 (DAT-2 RealWebPhoto v4) — CC BY 4.0, attribution required

- Author: Philip Hofmann (Phhofm), 4xRealWebPhoto_v4_dat2. Source: https://github.com/Phhofm/models (release
  `4xRealWebPhoto_v4_dat2`, file `4xRealWebPhoto_v4_dat2.safetensors`; repository commit 43a9792f0b7fda901216fbcceb925af9885eafbd).
- Architecture: DAT, Zheng Chen et al., https://github.com/zhengchen1999/DAT, Apache License 2.0 (text at the end of this file).
- Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/legalcode (the release text states "CC-BY-4.0").
- Attribution: "4xRealWebPhoto_v4_dat2" by Philip Hofmann (Phhofm), https://github.com/Phhofm/models, licensed under CC BY 4.0;
  DAT: Zheng Chen et al., https://github.com/zhengchen1999/DAT (Apache-2.0). Changes: converted to MLX safetensors.
- Caveat: the repository has no licence file; the training data and the pretrained starting point are not established.

### 4xNomos8kHAT-L_otf (HAT-L Nomos8k otf) — CC BY 4.0, attribution required

- Author: Philip Hofmann (Phhofm), 4xNomos8kHAT-L_otf. Source: https://github.com/Phhofm/models (release
  `4xNomos8kHAT-L_otf`, file `4xNomos8kHAT-L_otf.safetensors`; repository commit 43a9792f0b7fda901216fbcceb925af9885eafbd).
- Architecture: HAT, Xiangyu Chen et al., https://github.com/XPixelGroup/HAT, Apache License 2.0 (text at the end of this file).
- Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/legalcode (the release text states "CC BY 4.0").
- Attribution: "4xNomos8kHAT-L_otf" by Philip Hofmann (Phhofm), https://github.com/Phhofm/models, licensed under CC BY 4.0;
  HAT: Xiangyu Chen et al., https://github.com/XPixelGroup/HAT (Apache-2.0). Changes: converted to MLX safetensors.
- Caveat: the training data (the author's Nomos8k photographs) and the pretrained starting point are not established.

### SwinIR-L real-world GAN x4 — Apache License 2.0

- Author: Jingyun Liang et al., SwinIR, https://github.com/JingyunLiang/SwinIR. Source: release `v0.0`, file
  `003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth` (repository commit 6545850fbf8df298df73d81f3e8cba638787c8bd).
- Licence: Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0.txt (text at the end of this file). The upstream
  repository has no NOTICE file. Changes: converted to MLX safetensors.
- Caveat: the training data is not established.

## Anime and illustration networks (stills; the first two also video)

Networks marked **NON-COMMERCIAL** may not be used commercially (no commercial bundle, no paid service); the app shows their
licence before the download.

### realesr-animevideov3, RealESRGAN_x4plus, RealESRGAN_x4plus_anime_6B — BSD-3-Clause

- Copyright (c) 2021, Xintao Wang. https://github.com/xinntao/Real-ESRGAN. The BSD 3-Clause licence text is in the section
  "Real-ESRGAN realesr-general-x4v3" above, and applies to these networks unchanged.
- Sources (release assets, no separate weights licence): `realesr-animevideov3.pth` (release v0.2.5.0),
  `RealESRGAN_x4plus.pth` (release v0.1.0), `RealESRGAN_x4plus_anime_6B.pth` (release v0.2.2.4).
- Attribution: Xintao Wang et al., Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN). Changes: converted to MLX safetensors.
  The x4plus network is also used by 4xHFA2k (below) as its starting point.

### Real-CUGAN (11 variants) — MIT License

- Copyright (c) 2022 bilibili. https://github.com/bilibili/ailab/tree/main/Real-CUGAN. Weights: `updated_weights.zip` of the
  `Real-CUGAN` release (bilibili/ailab, repository commit 2799af78ef105b414cc4b796c67c8511acdcdf6f). Variants: 2x conservative,
  2x no-denoise, 2x denoise1x, 2x denoise2x, 2x denoise3x; 3x conservative, 3x no-denoise, 3x denoise3x; 4x conservative,
  4x no-denoise, 4x denoise3x.
- Licence: the repository's `Real-CUGAN/LICENSE` (MIT). The repository's GitHub licence field is empty and the weights carry no
  separate statement: the MIT licence is applied to the weights by inference, not independently confirmed.
- Changes: converted to MLX safetensors.

```
MIT License

Copyright (c) 2022 bilibili

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 4xHFA2k and 2xHFA2kCompact — CC BY 4.0, attribution required

- Author: Phhofm (model), musl (HFA2k dataset). Source: https://github.com/Phhofm/models (repository commit
  43a9792f0b7fda901216fbcceb925af9885eafbd; `4xHFA2k/4xHFA2k.pth`, `2xHFA2kCompact/2xHFA2kCompact.pth`).
- Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/legalcode (stated by the author in each model's README).
- Attribution: "4xHFA2k" and "2xHFA2kCompact" by Phhofm, https://github.com/Phhofm/models, dataset HFA2k by musl, licensed under
  CC BY 4.0. Changes: converted to MLX safetensors (fp16; values rounded to fp16).
- Caveat: the repository has no licence file; the HFA2k dataset (frames from modern anime films) and its rights are not established.
  4xHFA2k was fine-tuned from RealESRGAN_x4plus (BSD-3-Clause, above).

### 2x-AnimeJaNai-HD-V3-Compact and 2x-AnimeJaNai-HD-V3-UltraCompact — CC BY-NC-SA 4.0 — NON-COMMERCIAL

- Author: the-database (AnimeJaNai HD V3), https://github.com/the-database/mpv-upscale-2x_animejanai (release 3.0.0,
  `2x_AnimeJaNai_HD_V3_ModelsOnly.zip`).
- Licence: CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode. Non-commercial and share-alike: the
  converted weights are published under the same licence.
- Attribution: "AnimeJaNai HD V3" by the-database, https://github.com/the-database/mpv-upscale-2x_animejanai, licensed under
  CC BY-NC-SA 4.0. Changes: converted to MLX safetensors (fp16; values rounded to fp16).

### 4x-AnimeSharp — CC BY-NC-SA 4.0 — NON-COMMERCIAL

- Author: Kim2091, https://huggingface.co/Kim2091/AnimeSharp (commit 7696d95ced82b0c1f2a41f6ac73336133f0a90e1; also named
  4x-TextSharpV1, an interpolation of 4x-UltraSharp and 4x-TextSharp-v0.5).
- Licence: CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode (the model card states
  `license: cc-by-nc-sa-4.0`). Non-commercial and share-alike: the converted weights are published under the same licence.
- Attribution: "4x-AnimeSharp" by Kim2091, https://huggingface.co/Kim2091/AnimeSharp, licensed under CC BY-NC-SA 4.0.
  Changes: converted to MLX safetensors (fp16; values rounded to fp16).

### 4x-IllustrationJaNai-V1-ESRGAN — CC BY-NC-SA 4.0 — NON-COMMERCIAL

- Author: the-database (IllustrationJaNai V1), https://github.com/the-database/MangaJaNai (release 1.0.0,
  `IllustrationJaNai_V1_ModelsOnly.zip`, file `4x_IllustrationJaNai_V1_ESRGAN_135k.pth`).
- Licence: CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode. Non-commercial and share-alike: the
  converted weights are published under the same licence.
- Attribution: "IllustrationJaNai V1" by the-database, https://github.com/the-database/MangaJaNai, licensed under CC BY-NC-SA 4.0.
  Changes: converted to MLX safetensors (fp16; values rounded to fp16).

### 2x-AniScale-2-Compact — CC BY-NC 4.0 — NON-COMMERCIAL

- Author: Sirosky (AniScale 2), https://github.com/Sirosky/Upscale-Hub (release `AniScale2`, file
  `2x_AniScale2S_Compact_i8_60K.pth`).
- Licence: CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/legalcode. Non-commercial; the converted weights are
  published under the same licence.
- Attribution: "AniScale 2" by Sirosky, https://github.com/Sirosky/Upscale-Hub, licensed under CC BY-NC 4.0. Changes: converted
  to MLX safetensors (fp16; values rounded to fp16).

### 2x-Ani4Kv2-Compact — CC BY-NC 4.0 — NON-COMMERCIAL

- Author: Sirosky (Ani4K v2), https://github.com/Sirosky/Upscale-Hub (release `Ani4K-v2`, file
  `2x_Ani4Kv2_G6i2_Compact_107500.pth`).
- Licence: CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/legalcode. Non-commercial; the converted weights are
  published under the same licence.
- Attribution: "Ani4K v2" by Sirosky, https://github.com/Sirosky/Upscale-Hub, licensed under CC BY-NC 4.0. Changes: converted to
  MLX safetensors (fp16; values rounded to fp16).

## Media I/O — Apple system frameworks

Upscaler reads and writes video, audio and images with the AVFoundation, VideoToolbox, CoreVideo and ImageIO frameworks that ship with
macOS. No codec library is bundled with Upscaler.

## MLX Swift — MIT License

Linked into the engine (`qu-engine`), version 0.33.0. https://github.com/ml-explore/mlx-swift
Full text, copied from the `LICENSE` file of that release:

```
MIT License

Copyright (c) 2023 ml-explore

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## swift-numerics — Apache License 2.0

Linked into the engine through MLX Swift, version 1.1.1. https://github.com/apple/swift-numerics
The licence is the Apache License 2.0 whose text is given below ("Apache License 2.0 (full text ..."). The `LICENSE.txt` file of the
checkout, including its runtime library exception, is reproduced here:

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

    1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

    2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

    3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

    4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

    5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

    6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

    7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

    8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

    9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

    END OF TERMS AND CONDITIONS

    APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

    Copyright [yyyy] [name of copyright owner]

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.



## Runtime Library Exception to the Apache 2.0 License: ##


    As an exception, if you use this Software to compile your source code and
    portions of this Software are embedded into the binary product as a result,
    you may redistribute such product without providing attribution as would
    otherwise be required by Sections 4(a), 4(b) and 4(d) of the License.
```

## Apache License 2.0 (full text, applies to SeedVR2, VOSR, DAT, HAT and SwinIR-L)

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "{}"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright 2025 seed

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
