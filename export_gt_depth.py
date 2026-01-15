# Copyright Niantic 2019. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the Monodepth2 licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

from __future__ import absolute_import, division, print_function

import os

import argparse
import numpy as np
import PIL.Image as pil
import cv2

from skimage import exposure
from utils import readlines
from kitti_utils import generate_depth_map
import tifffile as tiff


def export_gt_depths_kitti():

    parser = argparse.ArgumentParser(description='export_gt_depth')
    # /well/rittscher/projects/3d_ziang/endo_slam/UnityCam
    parser.add_argument('--data_path',
                        type=str,
                        help='path to the root of the KITTI data',
                        required=True)
    parser.add_argument('--split',
                        type=str,
                        help='which split to export gt from',
                        required=True,
                        choices=["eigen", "eigen_benchmark", "endo", "endo_2", "endo_slam", "simuscope","c3vd"])
    opt = parser.parse_args()

    split_folder = os.path.join(os.path.dirname(__file__), "splits", opt.split)
    lines = readlines(os.path.join(split_folder, "test_files.txt"))
    # lines_endo_slam_colon = readlines(os.path.join(split_folder, "test_files_intestine.txt"))

    print("Exporting ground truth depths for {}".format(opt.split))

    gt_depths = []
    for line in lines:

        folder, frame_id, _ = line.split()
        frame_id = int(frame_id)

        if opt.split == "eigen":
            calib_dir = os.path.join(opt.data_path, folder.split("/")[0])
            velo_filename = os.path.join(opt.data_path, folder,
                                         "velodyne_points/data", "{:010d}.bin".format(frame_id))
            gt_depth = generate_depth_map(calib_dir, velo_filename, 2, True)
        elif opt.split == "eigen_benchmark":
            gt_depth_path = os.path.join(opt.data_path, folder, "proj_depth",
                                         "groundtruth", "image_02", "{:010d}.png".format(frame_id))
            gt_depth = np.array(pil.open(gt_depth_path)).astype(np.float32) / 256

        elif opt.split == "endo":
            gt_depth_path = os.path.join(opt.data_path, folder, "{}{:04d}{}".format('Depth_',frame_id,'.png'))
            gt_depth = np.array(pil.open(gt_depth_path)).astype(np.float32)/65535.0
            # gt_depth = exposure.rescale_intensity(gt_depth, in_range=(0, 65535), out_range=(0, 1))
          

        elif opt.split == "endo_2":
            gt_depth_path = os.path.join(opt.data_path, folder, "{}{:04d}{}".format('Depth_',frame_id,'.png'))
            gt_depth = np.array(pil.open(gt_depth_path)).astype(np.float32)/65535.0
            # gt_depth = exposure.rescale_intensity(gt_depth, in_range=(0, 65535), out_range=(0, 1))

    #     elif opt.split == "simuscope":
    #         f_str = f"{int(frame_id):07d}{'.png'}"
    #         gt_depth_path = os.path.join(opt.data_path, folder, 'depth_maps', f_str)
    #         gt_depth = np.array(pil.open(gt_depth_path).convert("L")).astype(np.float32)/255.0
        
    #     elif opt.split == "c3vd":
    #         f_str = f"{int(frame_id):04d}{'_depth.tiff'}"
    #         gt_depth_path = os.path.join(opt.data_path, folder, f_str)
    #         gt_depth = tiff.imread(gt_depth_path)/65535.0


        gt_depths.append(gt_depth.astype(np.float32))
    output_path = os.path.join(split_folder, "gt_depths.npz")
    
    # for line in lines_endo_slam_colon:
    #     folder, frame_id, _ = line.split()
    #     frame_id = int(frame_id)

    #     if opt.split == "endo_slam":
    #         gt_depth_path = os.path.join(opt.data_path, folder,'Pixelwise_Depths', "{}{:04d}{}".format('aov_image_',frame_id,'.png'))
    #         # gt_depth = cv2.imread(gt_depth_path)
    #         gt_depth = cv2.imread(gt_depth_path,cv2.IMREAD_GRAYSCALE)

    #         # r_channel = gt_depth[:, :, 2]  # R 通道 (BGR顺序中的最后一个)
    #         # g_channel = gt_depth[:, :, 1]  # G 通道

    #         # # 通过 R 和 G 通道恢复 16 位的深度图像
    #         # depth_16bit = (r_channel.astype(np.uint16) << 8) + g_channel.astype(np.uint16)
    #         # inverted_depth_image = (65535 - depth_16bit)/255/256

    #     gt_depths.append(gt_depth.astype(np.float32))

    # output_path = os.path.join(split_folder, "gt_depths_intestine.npz")

    print("Saving to {}".format(opt.split))

    np.savez_compressed(output_path, data=np.array(gt_depths))


if __name__ == "__main__":
    export_gt_depths_kitti()

# python export_gt_depth.py --data_path /well/rittscher/projects/3d_ziang/SimuScope_dataset --split simuscope
# python export_gt_depth.py --data_path /well/rittscher/projects/3d_ziang/C3VD --split c3vd
