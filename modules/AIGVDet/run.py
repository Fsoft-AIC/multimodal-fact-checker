import sys
import argparse
import os
import cv2
import glob
import numpy as np
import torch
from PIL import Image
import pandas as pd
import torch
import torch.nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm

sys.path.append('core')
from raft import RAFT
from utils import flow_viz
from utils.utils import InputPadder
from natsort import natsorted
from utils1.utils import get_network, str2bool, to_cuda
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score,roc_auc_score

DEVICE = 'cuda'
# DEVICE = 'cpu'  # Changed to 'cpu'
device = torch.device(DEVICE)


def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)


def viz(img, flo, folder_optical_flow_path, imfile1):
    img = img[0].permute(1, 2, 0).cpu().numpy()
    flo = flo[0].permute(1, 2, 0).cpu().numpy()
    
    # map flow to RGB image
    flo = flow_viz.flow_to_image(flo)
    img_flo = np.concatenate([img, flo], axis=0)

    # extract filename safely (cross-platform)
    filename = os.path.basename(imfile1).strip()
    output_path = os.path.join(folder_optical_flow_path, filename)

    print(output_path)
    cv2.imwrite(output_path, flo)


def video_to_frames(video_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_filename = os.path.join(output_folder, f"frame_{frame_count:05d}.png")
        cv2.imwrite(frame_filename, frame)
        frame_count += 1
    
    cap.release()

    images = glob.glob(os.path.join(output_folder, '*.png')) + \
             glob.glob(os.path.join(output_folder, '*.jpg'))
    images = sorted(images)
    
    return images


# generate optical flow images
def OF_gen(args):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model, map_location=torch.device(DEVICE)))

    model = model.module
    model.to(DEVICE)
    model.eval()

    if not os.path.exists(args.folder_optical_flow_path):
        os.makedirs(args.folder_optical_flow_path)
        print(f'{args.folder_optical_flow_path}')

    with torch.no_grad():

        images = video_to_frames(args.path, args.folder_original_path)
        images = natsorted(images)

        for imfile1, imfile2 in zip(images[:-1], images[1:]):
            image1 = load_image(imfile1)
            image2 = load_image(imfile2)

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            flow_low, flow_up = model(image1, image2, iters=20, test_mode=True)

            viz(image1, flow_up,args.folder_optical_flow_path,imfile1)


def RUN(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help="restore checkpoint",default="raft_model/raft-things.pth")
    parser.add_argument('--path', help="dataset for evaluation",default="video/000000.mp4")
    parser.add_argument('--folder_original_path', help="dataset for evaluation_frames",default="frame/000000")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
    parser.add_argument('--folder_optical_flow_path',help="the results to save",default="optical_result/000000")
    parser.add_argument(
        "-mop",
        "--model_optical_flow_path",
        type=str,
        default="checkpoints/optical.pth",
    )
    parser.add_argument(
        "-mor",
        "--model_original_path",
        type=str,
        default="checkpoints/original.pth",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.5,
    )
    parser.add_argument("--use_cpu", action="store_true", help="uses gpu by default, turn on to use cpu")
    parser.add_argument("--arch", type=str, default="resnet50")
    parser.add_argument("--aug_norm", type=str2bool, default=True)
    args = parser.parse_args(args)

    OF_gen(args)

    # Load models
    model_op = get_network(args.arch)
    state_dict = torch.load(args.model_optical_flow_path, map_location='cpu')
    model_op.load_state_dict(state_dict["model"] if "model" in state_dict else state_dict)
    model_op.eval().to(device)

    model_or = get_network(args.arch)
    state_dict = torch.load(args.model_original_path, map_location='cpu')
    model_or.load_state_dict(state_dict["model"] if "model" in state_dict else state_dict)
    model_or.eval().to(device)

    # Transform
    trans = transforms.Compose([
        transforms.CenterCrop((448, 448)),
        transforms.ToTensor(),
    ])

    # Process original frames
    original_file_list = sorted(
        glob.glob(os.path.join(args.folder_original_path, "*.jpg")) +
        glob.glob(os.path.join(args.folder_original_path, "*.png")) +
        glob.glob(os.path.join(args.folder_original_path, "*.JPEG"))
    )
    original_prob_sum = 0
    for img_path in tqdm(original_file_list, desc="Original", dynamic_ncols=True, disable=len(original_file_list) <= 1):
        img = Image.open(img_path).convert("RGB")
        img = trans(img)
        if args.aug_norm:
            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        in_tens = img.unsqueeze(0).to(device)
        with torch.no_grad():
            prob = model_or(in_tens).sigmoid().item()
        original_prob_sum += prob

    original_prob = original_prob_sum / len(original_file_list)
    print(f"Original prob: {original_prob:.4f}")

    # Process optical flow frames
    optical_file_list = sorted(
        glob.glob(os.path.join(args.folder_optical_flow_path, "*.jpg")) +
        glob.glob(os.path.join(args.folder_optical_flow_path, "*.png")) +
        glob.glob(os.path.join(args.folder_optical_flow_path, "*.JPEG"))
    )
    optical_prob_sum = 0
    for img_path in tqdm(optical_file_list, desc="Optical Flow", dynamic_ncols=True, disable=len(optical_file_list) <= 1):
        img = Image.open(img_path).convert("RGB")
        img = trans(img)
        if args.aug_norm:
            img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        in_tens = img.unsqueeze(0).to(device)
        with torch.no_grad():
            prob = model_op(in_tens).sigmoid().item()
        optical_prob_sum += prob

    optical_prob = optical_prob_sum / len(optical_file_list)
    print(f"Optical prob: {optical_prob:.4f}")

    final_prob = (original_prob + optical_prob) / 2
    print(f"predict: {final_prob}")
    
    real_score = 1 - final_prob
    fake_score = final_prob
    print(f"Confidence scores - Real: {real_score:.4f}, Fake: {fake_score:.4f}")

    return {
        "original_prob": original_prob,
        "optical_prob": optical_prob,
        "final_predict": final_prob,
        "real_score": real_score,
        "fake_score": fake_score
    }