# IS-RoadDet

Research code for **IS-RoadDet: Road Vector Graph Detection with Intersections and Road Segments from High Resolution Remote Sensing Imagery**.

[Paper](https://doi.org/10.1109/TGRS.2024.3483113) · [Project page](https://rsidea.whu.edu.cn/is-road.htm)

IS-RoadDet detects road segment instances and intersections in high-resolution remote sensing imagery, then connects them into a road vector graph. The implementation is based on [MMDetection](https://github.com/open-mmlab/mmdetection).

## Data Preparation

The model uses road instance masks and intersection masks. Starting from the road `LineString` annotations in SpaceNet or CityScale, run the following scripts from the repository root to prepare COCO-format road instance annotations and intersection masks.

| Step | Script | Output |
| --- | --- | --- |
| 1 | [`create_label.py`](data/prepare_data/prepare_data/create_label.py) | Individual road segment `LineString` annotations |
| 2 | [`graph2instance_mask.py`](data/prepare_data/prepare_data/graph2instance_mask.py) | Road segment instance masks |
| 3 | [`shapes_to_coco.py`](data/prepare_data/prepare_data/shapes_to_coco.py) | COCO-format instance annotations |
| 4 | [`pointmask_maker.py`](data/prepare_data/prepare_data/pointmask_maker.py) | Intersection masks |

Set the input and output paths in each script for your dataset before running it with `python`.

## Training

Update the dataset paths in your MMDetection configuration file. Replace `your_config.py` with the configuration you want to use.

```bash
CUDA_VISIBLE_DEVICES=3 python tools/train.py \
  configs/your_config.py \
  --work-dir work_dirs/exp
```

## Inference

Use the same configuration and the checkpoint from your training run.

```bash
python tools/test.py \
  configs/your_config.py \
  work_dirs/exp/epoch_24.pth \
  --work-dir work_dirs/exp \
  --show \
  --show-dir test_out/
```

Before running inference, set the output path for the predicted intersection masks in [`cascade_rcnn_point.py`](mmdet/models/detectors/cascade_rcnn_point.py). If you use a different detector, update the corresponding path in its implementation.

## Road Graph Reconstruction

The ICS step connects predicted road segment instances and intersections into a road vector graph. Set the input and output paths in the script, then run:

```bash
python ics/point_segment2graph_v5.py
```

Analysis and evaluation scripts are available in [`tools_road/`](tools_road/).

## Citation

```bibtex
@article{yang2024isroaddet,
  title   = {{IS-RoadDet}: Road Vector Graph Detection with Intersections and Road Segments from High Resolution Remote Sensing Imagery},
  author  = {Yang, Ruoyu and Zhong, Yanfei and Liu, Yinhe and Chen, Ding and Pan, Yu},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2024},
  doi     = {10.1109/TGRS.2024.3483113}
}
```

## Acknowledgments

We acknowledge MMDetection, RNGDet, Sat2Graph, and GAMSNet (*Globally Aware Road Detection Network with Multi-Scale Residual Learning*).

## Copyright and Usage

Copyright belongs to the Intelligent Remote Sensing Data Extraction, Analysis and Application Research Group ([RSIDEA](https://rsidea.whu.edu.cn/)) at the State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing (LIESMARS), Wuhan University.

IS-RoadDet is available for academic use only. Please cite the paper above when using this work. Commercial use is prohibited.
