import os
import csv
import time
import glob
import rasterio
import pystac_client

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from rtree import index
from pyproj import Transformer
from affine import Affine
from rasterio.warp import transform
from rasterio.windows import Window
from rasterio.transform import from_bounds


class SurveyProcessor:
    def __init__(self, geojson_path, catalog_url, patch_size=256, buffer=5000, resolution=0.5, epsg=3067):
        self.geojson_path = geojson_path
        self.catalog_url = catalog_url
        self.patch_size = patch_size
        self.buffer = buffer
        self.resolution = resolution
        self.epsg = epsg
        self.survey_df = None
        self.catalog = None
        self.mapping_file = None
        self.collection_indexes = {}

    def build_spatial_index_for_collection(self, collection_name, raster_dir):
        spatial_index = index.Index()
        file_map = {}

        file_list = glob.glob(os.path.join(raster_dir, "*.tif"))

        for idx, file_path in enumerate(file_list):
            with rasterio.open(file_path) as src:
                bounds = src.bounds
                spatial_index.insert(idx, (bounds.left, bounds.bottom, bounds.right, bounds.top))
                file_map[idx] = (file_path, src.crs)

        self.collection_indexes[collection_name] = {
            "spatial_index": spatial_index,
            "file_map": file_map,
        }
        print(f"Spatial index built for collection '{collection_name}'.")

    def query_spatial_index_for_collection(self, collection_name, lon, lat, survey_crs="EPSG:4326"):
        if collection_name not in self.collection_indexes:
            raise ValueError(f"Spatial index for collection '{collection_name}' has not been built.")

        spatial_index = self.collection_indexes[collection_name]["spatial_index"]
        file_map = self.collection_indexes[collection_name]["file_map"]

        first_raster_crs = list(file_map.values())[0][1]  # Get the CRS of the first raster
        transformer = Transformer.from_crs(survey_crs, first_raster_crs.to_string(), always_xy=True)
        lon_trans, lat_trans = transformer.transform(lon, lat)

        for idx in spatial_index.intersection((lon_trans, lat_trans, lon_trans, lat_trans)):
            file_path, raster_crs = file_map[idx]

            if raster_crs.to_string() != first_raster_crs.to_string():
                continue

            with rasterio.open(file_path) as src:
                if (src.bounds.left <= lon_trans <= src.bounds.right and
                    src.bounds.bottom <= lat_trans <= src.bounds.top):
                    return file_path  # Return the relevant file path

        return None

    def process_survey_point_with_spatial_index(self, idx, output_dir, sequence_num):
        if self.survey_df is None:
            raise ValueError("Survey data has not been loaded.")

        lon = self.survey_df["x"].iloc[idx]
        lat = self.survey_df["y"].iloc[idx]
        year = self.survey_df["year"].iloc[idx]

        if pd.isna(lon) or pd.isna(lat) or pd.isna(year):
            print(f"Skipping survey point {idx} due to missing data: Lon={lon}, Lat={lat}, Year={year}")
            return

        print(f"Processing survey point {idx}: Lat={lat}, Lon={lon}, Year={year}")

        relevant_file = self.query_spatial_index(lon, lat)

        if relevant_file:
            print(f"Relevant raster found: {relevant_file}")
            self.create_native_patch(lon, lat, relevant_file, output_dir, sequence_num, "patch", "")
        else:
            print(f"No raster found containing survey point {idx}.")

    def load_survey_data(self, preprocessed_path=None):
        if preprocessed_path is None:
            preprocessed_path = os.path.join(os.path.basename(self.geojson_path), "survey_data.csv")

        if os.path.exists(preprocessed_path):
            print(f"Loading preprocessed survey data from {preprocessed_path}...")
            self.survey_df = pd.read_csv(preprocessed_path)
        else:
            print(f"Preprocessed survey data not found. Loading from GeoJSON at {self.geojson_path}...")
            gdf = gpd.read_file(self.geojson_path)

            if gdf.crs != "EPSG:4326":
                gdf = gdf.to_crs("EPSG:4326")

            gdf["x"] = gdf.geometry.x
            gdf["y"] = gdf.geometry.y
            if "survey_date" in gdf.columns:
                gdf["survey_date"] = pd.to_datetime(gdf["survey_date"], errors="coerce")
                gdf["year"] = gdf["survey_date"].dt.year

            self.survey_df = gdf.drop(columns="geometry")
            print("Survey data loaded and processed successfully.")
            print(f"Saving preprocessed survey data to {preprocessed_path}...")
            self.survey_df.to_csv(preprocessed_path, index=False)

    def load_survey_data(self):
        gdf = gpd.read_file(self.geojson_path)

        if gdf.crs != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")

        gdf["x"] = gdf.geometry.x
        gdf["y"] = gdf.geometry.y

        if "survey_date" in gdf.columns:
            gdf["survey_date"] = pd.to_datetime(gdf["survey_date"], errors="coerce")
            gdf["year"] = gdf["survey_date"].dt.year

        self.survey_df = gdf.drop(columns="geometry")
        print("Survey data loaded successfully.")

    def connect_to_catalog_with_retry(self, retries=3, delay=5):
        for attempt in range(retries):
            try:
                self.catalog = pystac_client.Client.open(self.catalog_url)
                print(f"Connected to catalog: {self.catalog.title}")
                return
            except pystac_client.exceptions.APIError as e:
                print(f"Connection failed: {e}. Retrying {retries - attempt - 1} more times...")
                time.sleep(delay)
        raise ConnectionError(f"Failed to connect to STAC catalog after {retries} retries.")
    
    def search_catalog(self, lon, lat, year, collections):
        print(lon, lat)
        results = []
        try:
            for collection, options in collections.items():
                if "data_path" in options:
                    print(f"Using local data path for collection {collection}: {options['data_path']}")

                    data_path = options["data_path"]
                    file_list = glob.glob(os.path.join(data_path, "*.tif"))

                    search_year = options.get("year", year)
                    if search_year is not None:
                        print(f"Filtering files in {data_path} for year {search_year}")
                        file_list = [f for f in file_list if str(search_year) in os.path.basename(f)]
                    
                    for file_path in file_list:
                        pseudo_item = {
                            "collection": collection,
                            "store_dataframe": options.get("store_dataframe", False),
                            "assets": {
                                os.path.basename(file_path): {
                                    "href": file_path,
                                    "type": "image/tiff",
                                },
                            "prefix": options.get("prefix", ""),
                            }
                        }
                        results.append(pseudo_item)
                    
                    # Skip to the next collection if local data is processed
                    continue
                
                search_year = options.get("year", year)
                print(f"Searching STAC for collection {collection} and year {search_year}")
                search = self.catalog.search(
                    intersects={"type": "Point", "coordinates": [lon, lat]},
                    collections=[collection],
                    datetime=f"{search_year}-01-01/{search_year}-12-31",
                )
                items = search.item_collection()
                if items:
                    for item in items:
                        wrapped_item = {
                            "item": item,
                            "store_dataframe": options.get("store_dataframe", False),
                            "collection": collection,
                            "prefix": options.get("prefix", ""),
                        }
                        results.append(wrapped_item)
                    print(f"Found items in collection {collection} for year {search_year}.")
                else:
                    print(f"No items found in collection {collection} for year {search_year}.")
        except pystac_client.exceptions.APIError as e:
            print(f"STAC query failed for point ({lon}, {lat}): {e}")
        return results

    def extract_patch(self, lon, lat, raster_url, is_nir=False):
        with rasterio.open(raster_url) as src:
            lon_lat_crs = "EPSG:4326"  # WGS84
            raster_crs = src.crs
            x, y = rasterio.warp.transform(lon_lat_crs, raster_crs, [lon], [lat])
            x, y = x[0], y[0]

            py, px = src.index(x, y)

            px = max(0, min(px, src.width - 1))
            py = max(0, min(py, src.height - 1))

            window = Window(
                col_off=max(0, px - self.patch_size // 2),
                row_off=max(0, py - self.patch_size // 2),
                width=min(self.patch_size, src.width - px + self.patch_size // 2),
                height=min(self.patch_size, src.height - py + self.patch_size // 2),
            )

            patch = src.read(window=window)
            transform = src.window_transform(window)

            scale_factor_x = src.res[0] / self.resolution  # src.res[0] is the original x resolution
            scale_factor_y = src.res[1] / self.resolution  # src.res[1] is the original y resolution
            new_width = int(patch.shape[2] * scale_factor_x)
            new_height = int(patch.shape[1] * scale_factor_y)
            new_transform = transform * Affine.scale(1 / scale_factor_x, 1 / scale_factor_y)

            resampled_patch = np.empty((patch.shape[0], new_height, new_width), dtype=patch.dtype)
            for i in range(patch.shape[0]):
                resampled_patch[i], _ = rasterio.warp.reproject(
                    source=patch[i],
                    destination=resampled_patch[i],
                    src_transform=transform,
                    dst_transform=new_transform,
                    src_crs=src.crs,
                    dst_crs=src.crs,
                    resampling=rasterio.enums.Resampling.bilinear,
                )

            if is_nir:
                resampled_patch = resampled_patch[0:1, :, :].astype(np.uint8)  # Selects the first band (shape: (1, height, width))

            return resampled_patch, new_transform, src.crs

    def save_patch_as_tiff(
        self, patch, transform, crs, output_dir, filename, band_descriptions
    ):
        patches_dir = os.path.join(output_dir, "Images")
        os.makedirs(patches_dir, exist_ok=True)

        file_path = os.path.join(patches_dir, filename)

        profile = {
            "driver": "GTiff",
            "height": patch.shape[1],
            "width": patch.shape[2],
            "count": patch.shape[0],
            "dtype": patch.dtype,
            "crs": crs,
            "transform": transform,
        }

        with rasterio.open(file_path, "w", **profile) as dst:
            dst.write(patch)
            for i, description in enumerate(band_descriptions, start=1):
                dst.set_band_description(i, description)

        print(f"Patch saved to {file_path} with band descriptions: {band_descriptions}")
        return file_path

    def plot_patch(self, patch):
        norm_patch = (patch - np.nanmin(patch)) / (np.nanmax(patch) - np.nanmin(patch))
        plt.figure(figsize=(8, 8))
        plt.imshow(norm_patch.transpose(1, 2, 0))  # Assuming multi-band raster
        plt.title("Patch Centered at Specified Lat/Lon")
        plt.axis("off")
        plt.show()

    def create_separate_patches(self, lon, lat, items, output_dir, sequence_num, asset_keys):
        saved_files = []
        
        for i, asset_key in enumerate(asset_keys):
            asset_href = items[i]["assets"][asset_key]["href"]

            # Extract patch using local or STAC-based assets
            patch, patch_transform, patch_crs = self.extract_patch(lon, lat, asset_href)
            
            patch_filename = f"{asset_key.split('_')[0]}_patch_{sequence_num:05d}.tif"
            band_descriptions = ["Band " + str(j + 1) for j in range(patch.shape[0])]
            
            file_path = self.save_patch_as_tiff(
                patch, patch_transform, patch_crs, output_dir, patch_filename, band_descriptions
            )
            saved_files.append(file_path)
        
        return saved_files

    def create_native_patch(self, lon, lat, raster_url, output_dir, sequence_num, asset_key, prefix):
        with rasterio.open(raster_url) as src:
            lon_lat_crs = "EPSG:4326"  # WGS84
            raster_crs = src.crs
            x, y = rasterio.warp.transform(lon_lat_crs, raster_crs, [lon], [lat])
            x, y = x[0], y[0]

            py, px = src.index(x, y)

            px = max(0, min(px, src.width - 1))
            py = max(0, min(py, src.height - 1))

            window = Window(
                col_off=max(0, px - self.patch_size // 2),
                row_off=max(0, py - self.patch_size // 2),
                width=self.patch_size,
                height=self.patch_size,
            )

            patch = src.read(window=window)
            transform = src.window_transform(window)

            patch_filename = f"{prefix}_patch_{sequence_num:05d}.tif"
            band_descriptions = ["Band " + str(j + 1) for j in range(patch.shape[0])]

            file_path = self.save_patch_as_tiff(
                patch, transform, src.crs, output_dir, patch_filename, band_descriptions
            )
            print(f"Saved patch for collection {asset_key} at native resolution: {file_path}")

    def process_survey_point(self, idx, output_dir, sequence_num, collections):
        if self.survey_df is None:
            raise ValueError("Survey data has not been loaded.")

        lon = self.survey_df["x"].iloc[idx]
        lat = self.survey_df["y"].iloc[idx]
        year = self.survey_df["year"].iloc[idx]

        if pd.isna(lon) or pd.isna(lat) or pd.isna(year):
            print(f"Skipping survey point {idx} due to missing data: Lon={lon}, Lat={lat}, Year={year}")
            return

        print(f"Processing survey point {idx}: Lat={lat}, Lon={lon}, Year={year}")

        items = self.search_catalog(lon, lat, year, collections)

        for wrapped_item in items:
            try:
                if "item" in wrapped_item:
                    item = wrapped_item["item"]
                    store_dataframe = wrapped_item["store_dataframe"]
                    collection = wrapped_item["collection"]
                    asset_key = list(item.assets.keys())[0]
                    asset_href = item.assets[asset_key].href
                    prefix = wrapped_item["prefix"]
                else:  # Handle pseudo-STAC items
                    store_dataframe = wrapped_item["store_dataframe"]
                    collection = wrapped_item["collection"]
                    asset_key = list(wrapped_item["assets"].keys())[0]
                    asset_href = wrapped_item["assets"][asset_key]["href"]
                    prefix = wrapped_item["prefix"]

                if store_dataframe:
                    self.store_dataframe(lon, lat, asset_href, collection)
                else:
                    self.create_native_patch(lon, lat, asset_href, output_dir, sequence_num, asset_key, prefix)
            except Exception as e:
                print(f"Failed to process survey point {idx} for collection {collection} due to error: {e}")

    def store_dataframe(self, lon, lat, raster_url, collection):
        with rasterio.open(raster_url) as src:
            transformer = Transformer.from_crs("EPSG:4326", src.crs.to_string(), always_xy=True)
            x, y = transformer.transform(lon, lat)

            try:
                row, col = src.index(x, y)
                print(f"Raster index for coordinates ({lon}, {lat}): Row={row}, Col={col}")

                values = [src.read(band + 1)[row, col] for band in range(src.count)]  # src.count gives total number of bands

                daily_values = {
                    "collection": collection,
                    "longitude": lon,
                    "latitude": lat,
                    **{f"day_{band + 1}": values[band] for band in range(len(values))}
                }

                new_row = pd.DataFrame([daily_values])
                self.survey_df = pd.concat([self.survey_df, new_row], ignore_index=True)

                # print(f"Stored values for collection {collection}: {values}")
            except IndexError:
                print(f"Coordinates ({x}, {y}) are outside the raster bounds.")
            
    def record_mapping(self, sequence_num, patch_file, survey_idx, lon, lat, year):
        if not self.mapping_file:
            raise ValueError("Mapping file path is not set.")

        file_exists = os.path.isfile(self.mapping_file)

        with open(self.mapping_file, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists:
                writer.writerow(
                    [
                        "Sequence",
                        "Filename",
                        "SurveyIndex",
                        "Longitude",
                        "Latitude",
                        "Year",
                    ]
                )
            writer.writerow([sequence_num, patch_file, survey_idx, lon, lat, year])

        print(f"Metadata recorded: Sequence={sequence_num}, Filename={patch_file}")

    def setup_mapping_file(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        self.mapping_file = os.path.join(output_dir, "mapping.csv")
        if os.path.isfile(self.mapping_file):
            self.processed_sequences = pd.read_csv(self.mapping_file)["Sequence"].tolist()
            print(f"Loaded {len(self.processed_sequences)} processed sequences from mapping file.")
        else:
            self.processed_sequences = []
            print(f"No existing mapping file found. A new one will be created at {self.mapping_file}.")

    def process_all_survey_points(self, collections, output_dir, num_samples=None):
        total_points = len(self.survey_df)
        points_to_process = num_samples if num_samples is not None else total_points
        points_to_process = min(points_to_process, total_points)

        for sequence_num, idx in enumerate(range(points_to_process), start=1):
            try:
                print(f"\nProcessing survey point {idx}...")

                lon = self.survey_df["x"].iloc[idx]
                lat = self.survey_df["y"].iloc[idx]
                year = self.survey_df["year"].iloc[idx]

                if pd.isna(lon) or pd.isna(lat) or pd.isna(year):
                    print(f"Skipping survey point {idx} due to missing data: Lon={lon}, Lat={lat}, Year={year}")
                    continue

                for collection_name, options in collections.items():
                    print(f"\nProcessing collection: {collection_name}")

                    if "data_path" in options:
                        if collection_name not in self.collection_indexes:
                            self.build_spatial_index_for_collection(collection_name, options["data_path"])

                        relevant_file = self.query_spatial_index_for_collection(
                            collection_name, lon, lat
                        )

                        if relevant_file:
                            self.create_native_patch(
                                lon, lat, relevant_file, output_dir, sequence_num, collection_name, options["prefix"]
                            )
                        else:
                            print(f"No relevant file found in collection '{collection_name}' for survey point {idx}.")
                    else:
                        items = self.search_catalog(lon, lat, year, {collection_name: options})

                        for wrapped_item in items:
                            try:
                                if "item" in wrapped_item:
                                    # Process STAC-based item
                                    item = wrapped_item["item"]
                                    asset_key = list(item.assets.keys())[0]
                                    asset_href = item.assets[asset_key].href
                                    prefix = wrapped_item["prefix"]
                                    self.create_native_patch(
                                        lon, lat, asset_href, output_dir, sequence_num, asset_key, prefix
                                    )
                                else:
                                    # Process pseudo-STAC item (local raster)
                                    asset_key = list(wrapped_item["assets"].keys())[0]
                                    asset_href = wrapped_item["assets"][asset_key]["href"]
                                    prefix = wrapped_item["prefix"]
                                    self.create_native_patch(
                                        lon, lat, asset_href, output_dir, sequence_num, asset_key, prefix
                                    )
                            except Exception as e:
                                print(f"Error processing STAC item for {collection_name}: {e}")
            except Exception as e:
                print(f"Error processing survey point {idx}: {e}")


def main():
    geojson_path = "/Users/anisr/Documents/Finland_survey/dead_trees.geojson"
    catalog_url = "https://paituli.csc.fi/geoserver/ogc/stac/v1"
    patch_size = 256
    buffer = 5000
    resolution = 0.25  # in meters
    epsg = 3067
    output_dir = "/Users/anisr/Documents/Finland_pressure_impact/output"

    collections = {
        "canopy_height_model_at_fmi": {"data_path": "/Users/anisr/Documents/Finland_CHM/CHM_full","year": 2016,"prefix":"chm",},
        "luke_topographical_wetness_index_at_paituli": {"year": 2016,"prefix":"twi",},
        "luke_dtw_2m_0_5ha_threshold_at_paituli": {"year": 2023,"prefix":"dtw",},
        "fmi_daily_precipitation_predictions_10km_at_paituli": {"data_path": "/Users/anisr/Documents/Finland_pressure_impact/pcp/10km_daily_precipitation/geotiff","store_dataframe": True,"prefix":"pcp",},
    }

    processor = SurveyProcessor(
        geojson_path=geojson_path,
        catalog_url=catalog_url,
        patch_size=patch_size,
        buffer=buffer,
        resolution=resolution,
        epsg=epsg,
    )

    processor.load_survey_data()

    processor.connect_to_catalog_with_retry()

    processor.setup_mapping_file(output_dir)

    processor.process_all_survey_points(collections, output_dir, num_samples=4)


if __name__ == "__main__":
    main()

'''

Usage:

python misc/get_survey_patches_v1.py

'''