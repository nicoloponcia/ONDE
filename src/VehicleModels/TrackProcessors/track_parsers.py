import xml.etree.ElementTree as ET
import numpy as np
from pyproj import Transformer



def extract_xml(xml_file_path, idx_end=None):
    tree = ET.parse(xml_file_path)
    root = tree.getroot()

    data_tag = root.find('data')

    track_inner_X, track_inner_Y = [], []
    track_outer_X, track_outer_Y = [], []

    # LEFT (inner) boundary
    left_tag = data_tag.find('left_boundary')
    if left_tag is not None:
        x_text = left_tag.find('x').text.strip()
        y_text = left_tag.find('y').text.strip()
        track_inner_X = np.array([float(val) for val in x_text.split(',')])
        track_inner_Y = np.array([float(val) for val in y_text.split(',')])

    # RIGHT (outer) boundary
    right_tag = data_tag.find('right_boundary')
    if right_tag is not None:
        x_text = right_tag.find('x').text.strip()
        y_text = right_tag.find('y').text.strip()
        track_outer_X = np.array([float(val) for val in x_text.split(',')])
        track_outer_Y = np.array([float(val) for val in y_text.split(',')])

    if idx_end is not None:
        track_inner_X = track_inner_X[:idx_end]
        track_inner_Y = track_inner_Y[:idx_end]
        track_outer_X = track_outer_X[:idx_end]
        track_outer_Y = track_outer_Y[:idx_end]
        
    return track_inner_X, track_inner_Y, track_outer_X, track_outer_Y



def extract_kmz(inner_kmz_path,outer_kmz_path):
    
    def get_lon_lat(kml_path):
        tree = ET.parse(kml_path)
        root = tree.getroot()

        # Handle namespaces
        ns = {"kml": "http://www.opengis.net/kml/2.2"}

        # Find the LineString coordinates
        coords_text = root.find(".//kml:coordinates", ns).text.strip()
        coord_lines = coords_text.split()

        # Parse into lon, lat
        lon, lat = [], []
        for line in coord_lines:
            parts = line.split(",")  # lon,lat[,alt]
            lon.append(float(parts[0]))
            lat.append(float(parts[1]))
        return lon, lat
    
    
    lon_in, lat_in = get_lon_lat(inner_kmz_path)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)  # Replace 32633 with the correct UTM zone
    track_inner_X, track_inner_Y = transformer.transform(lon_in, lat_in)

    lon_out, lat_out = get_lon_lat(outer_kmz_path)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)  # Replace 32633 with the correct UTM zone
    track_outer_X, track_outer_Y = transformer.transform(lon_out, lat_out)

    lat_center = 0.5 * (lat_out[0] + lat_in[0])
    lon_center = 0.5 * (lon_out[0] + lon_in[0])

    return np.array(track_inner_X), np.array(track_inner_Y), np.array(track_outer_X), np.array(track_outer_Y), lon_center, lat_center



def create_test_straight(samples_no=100,length=100):
    track_inner_X = np.linspace(0, length, samples_no)
    track_inner_Y = -3 * np.ones(samples_no)
    track_outer_X = np.linspace(0, length, samples_no)
    track_outer_Y = 3 * np.ones(samples_no)
    return track_inner_X, track_inner_Y, track_outer_X, track_outer_Y



def create_test_circle(samples_no=100,radius=50):
    angles = np.linspace(0, 2 * np.pi, samples_no, endpoint=False)
    track_inner_X = radius * np.cos(angles)
    track_inner_Y = radius * np.sin(angles)
    track_outer_X = (radius + 6) * np.cos(angles)
    track_outer_Y = (radius + 6) * np.sin(angles)
    return track_inner_X, track_inner_Y, track_outer_X, track_outer_Y