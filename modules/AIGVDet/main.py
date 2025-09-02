# main.py
from run import RUN

import os
import json
import shutil
import argparse


def predict(input_path, output_path):
    results = {}

    if not os.path.isfile(input_path):
        print(f"File not found: {input_path}")
        return

    video_name = os.path.basename(input_path)
    video_id = os.path.splitext(video_name)[0]

    folder_original = f"frame/{video_id}"
    folder_optical = f"optical_result/{video_id}"

    args = [
        '--path', input_path,
        '--folder_original_path', folder_original,
        '--folder_optical_flow_path', folder_optical,
        '--model_optical_flow_path', 'checkpoints/optical.pth',
        '--model_original_path', 'checkpoints/original.pth'
    ]

    try:
        output = RUN(args)
        results[video_id] = {
            "video_name": video_name,
            "authentic_confidence_score": round(output["real_score"], 4),
            "synthetic_confidence_score": round(output["fake_score"], 4)
        }
    except Exception as e:
        print(f"Error processing {video_name}: {e}")
        results[video_id] = {
            "video_name": video_name,
            "error": str(e)
        }

    # Clean up intermediate folders
    for folder in [folder_original, folder_optical]:
        try:
            if os.path.exists(folder):
                shutil.rmtree(folder)
                print(f"Deleted folder: {folder}")
        except Exception as cleanup_error:
            print(f"Error deleting folder {folder}: {cleanup_error}")

    # Save all results to JSON
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True, help="Path to a single input video")
    parser.add_argument("--output_json", required=True, help="Path to save output JSON")
    args = parser.parse_args()

    predict(args.input_path, args.output_json)
