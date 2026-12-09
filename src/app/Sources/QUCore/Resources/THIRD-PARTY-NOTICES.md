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

## 4xNomos2_hq_drct-l weights (image mode) — CC-BY-4.0, attribution required

- **Use**: the faithful ×4 super-resolution weights (`Phips/4xNomos2_hq_drct-l` @
  `b2a537e13edc4c1108506df04ee0807ffc927d74`, file `4xNomos2_hq_drct-l.safetensors`), installed through the shared
  model store from the `quantum-suite` organisation.
- **Attribution**: "4xNomos2_hq_drct-l" by Philip Hofmann (Phhofm), https://huggingface.co/Phips/4xNomos2_hq_drct-l,
  licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: converted from fp32 to fp16;
  tensor names, shapes and values (apart from the rounding) unchanged.

## Media I/O — Apple system frameworks

Upscaler reads and writes video, audio and images with the AVFoundation, VideoToolbox, CoreVideo and ImageIO frameworks that ship with
macOS. No codec library is bundled with Upscaler.

## MLX Swift — MIT License

Copyright © 2024 Apple Inc. https://github.com/ml-explore/mlx-swift

## Apache License 2.0 (full text, applies to SeedVR2)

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
