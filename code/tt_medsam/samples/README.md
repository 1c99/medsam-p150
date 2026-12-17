# Samples

> **Release v0.2.** The `*.reference.json` files described here are not in this release. Accuracy check v2
> results are in `docs/ACCURACY.md`.


| file | sha256 | what |
| --- | --- | --- |
| `spleen_10_z026.png` | `fc20a10f8ef328fe6b0725fc77869094135685214bfdd7a103f683d5819acc09` | axial CT slice, 512 x 512, 8 bits |
| `spleen_10_z026.gt.png` | `21ae6880792d2cd842dbcd8c799707af32805337555ca40d02b16a7703795b6a` | its spleen mask (0 / 255) |
| `spleen_10_z026.reference.json` | `f0846ebbbffa75806a9c5b378d69f83a4e0065ad5b807f81b4739f719dc2df3f` | box prompt and the fp32 CPU reference output (mask as RLE, mask sha256, iou) |
| `spleen_33_z055.png` | `8575b002478f7222e28ef3690dadae06e8e1119912d27a8cae8c61d18549417c` | axial CT slice, 512 x 512, 8 bits |
| `spleen_33_z055.gt.png` | `c6221f440e642398f98af151f24dad60a50d2935d9ae024fe1597a41a10a44b7` | its spleen mask (0 / 255) |
| `spleen_33_z055.reference.json` | `61512cae90551e80f81095702924c66a3de1211d1cfd85b38f74032c466ce626` | box prompt and the fp32 CPU reference output |

## Source and licence

Medical Segmentation Decathlon, Task09_Spleen: `imagesTr/spleen_10.nii.gz` slice z=26 and `imagesTr/spleen_33.nii.gz`
slice z=55, with the matching `labelsTr` files. Data provider: Memorial Sloan Kettering Cancer Center, via the Medical
Segmentation Decathlon (Antonelli et al., "The Medical Segmentation Decathlon", Nature Communications 13, 4128, 2022;
Simpson et al., arXiv:1902.09063). Downloaded from https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar
(sha256 `dfeba347daae4fb08c38f4d243ab606b28b91b206ffc445ec55c35489fa65e60`). Licence: CC-BY-SA 4.0.

Changes: the CT volume was clipped to the abdomen window (level 40 HU, width 400 HU), rescaled to 0-255 over the whole
volume and cast to uint8, as `pre_CT_MR.py` in bowang-lab/MedSAM does; one axial slice was saved as PNG in SimpleITK
array order (rows = y, columns = x). Masks are the provided labels after MedSAM's small-object filter, saved as 0/255.
The `.reference.json` files are outputs of this package's fp32 CPU reference on these slices
(`code/scripts/make_goldens.py`) and carry the same licence.

ShareAlike: redistributions of these files or derivatives must carry the same CC-BY-SA 4.0 licence.

## Box prompt

`box_xyxy` is the ground-truth box of the mask, expanded by 20 px per side at 1024 px and mapped back to image pixels
(the upstream `infer_SAM_2D_npz.py` protocol); `box_1024_xyxy` is the same box at 1024 px.
