import os
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
import numpy as np

def resample_patch(input_path, output_path, target_resolution):
    """
    Resample a raster patch to the target resolution and save it.

    Parameters:
        input_path (str): Path to the input raster file.
        output_path (str): Path to save the resampled raster.
        target_resolution (float): Target resolution in the same units as the source file.
    """
    with rasterio.open(input_path) as src:
        # Calculate resampling scale factors
        scale_factor_x = src.res[0] / target_resolution
        scale_factor_y = src.res[1] / target_resolution

        # Calculate new dimensions
        new_width = int(src.width * scale_factor_x)
        new_height = int(src.height * scale_factor_y)

        # Define the new transform for the target resolution
        new_transform = src.transform * Affine.scale(1 / scale_factor_x, 1 / scale_factor_y)

        # Resample the data
        data = src.read(
            out_shape=(src.count, new_height, new_width),
            resampling=Resampling.bilinear
        )

        # Update metadata for the new resolution
        new_meta = src.meta.copy()
        new_meta.update({
            'height': new_height,
            'width': new_width,
            'transform': new_transform,
            'dtype': data.dtype
        })

        # Save the resampled raster
        with rasterio.open(output_path, 'w', **new_meta) as dst:
            dst.write(data)

        print(f"Resampled {os.path.basename(input_path)} to {target_resolution}m resolution.")


def process_folder(folder_path, target_resolution):
    """
    Process all raster files in a folder to resample them.

    Parameters:
        folder_path (str): Path to the folder containing raster files.
        target_resolution (float): Target resolution in the same units as the source files.
    """
    if not os.path.isdir(folder_path):
        raise ValueError(f"The folder path {folder_path} does not exist or is not a directory.")

    # Loop through all files in the folder
    for filename in os.listdir(folder_path):
        if filename.endswith('.tif'):  # Only process GeoTIFF files
            input_path = os.path.join(folder_path, filename)
            output_path = input_path  # Overwrite the original file
            try:
                resample_patch(input_path, output_path, target_resolution)
            except Exception as e:
                print(f"Failed to resample {filename}: {e}")


if __name__ == "__main__":
    folder_path = "/Users/anisr/Documents/Finland_survey/Images"  # Replace with the path to your folder
    target_resolution = 0.25  # 25cm resolution

    process_folder(folder_path, target_resolution)