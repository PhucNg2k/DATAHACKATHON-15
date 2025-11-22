import pandas as pd
import plotly.express as px
import folium
from folium.plugins import TimestampedGeoJson
import glob
import random
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.cluster import KMeans, DBSCAN
import numpy as np

def plot_vehicle_gps_csv(csv_path, time_col='datetime', lat_col='lat', lng_col='lng'):
    df = pd.read_csv(csv_path)
    fig = px.scatter_mapbox(
        df, lat=lat_col, lon=lng_col, color=time_col, 
        hover_data=[time_col], zoom=10, height=600,
        mapbox_style="open-street-map"
    )
    fig.show()

def plot_vehicle_gps_time_line(csv_path, time_col='datetime', lat_col='lat', lng_col='lng'):
    df = pd.read_csv(csv_path)
    # Convert time_col to time only (if datetime)
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col)
    # Use string format for time to avoid matplotlib TypeError
    times_str = df[time_col].dt.strftime('%H:%M:%S')
    #plt.figure(figsize=(12, 6))
    #plt.plot(times_str, df[lat_col], label='Latitude', marker='o', alpha=0.7)
    plt.plot(times_str, df[lng_col], label='Longitude', marker='o', alpha=0.7)
    plt.xlabel('Time')
    plt.gca().set_xticklabels([])  # Remove x-axis tick labels
    plt.ylabel('Coordinate')
    plt.title('Latitude and Longitude over Time')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def create_animated_map(csv_path, output_html="animated_map.html", lat_col="lat", lon_col="lng", time_col="datetime"):
    df = pd.read_csv(csv_path, parse_dates=[time_col])

    features = []
    for _, row in df.iterrows():
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [row[lon_col], row[lat_col]],
            },
            "properties": {
                "time": row[time_col].isoformat()
            }
        })

    m = folium.Map(location=[df[lat_col].mean(), df[lon_col].mean()], zoom_start=14)

    TimestampedGeoJson({
        "type": "FeatureCollection",
        "features": features,
    }, period="PT1S", add_last_point=True).add_to(m)

    m.save(output_html)
    print(f"Map saved to {output_html}")



DayName = 'Day30'
INP_DIR = f'/Users/cybercs/Documents/Competition/DataHackathon/Bus_route_data/Bus_route_data/extracted_vehicle/{DayName}'
BUSTOP_CSV = r'/Users/cybercs/Documents/Competition/DataHackathon/Bus_route_data/Bus_route_data/bus_stop.csv'

BUSTOP_DF = pd.read_csv(BUSTOP_CSV)


def create_final_points_map(csv_path, output_html="final_points_map.html", lat_col="lat", lon_col="lng"):
    df = pd.read_csv(csv_path)
    m = folium.Map(location=[df[lat_col].mean(), df[lon_col].mean()], zoom_start=14)
    for _, row in df.iterrows():
        folium.CircleMarker(
            location=[row[lat_col], row[lon_col]],
            radius=4,
            color='blue',
            fill=True,
            fill_opacity=0.7
        ).add_to(m)
    m.save(output_html)
    print(f"Final points map saved to {output_html}")

# Example usage:
# create_animated_map(data_path)
#data_path = '/Users/cybercs/Documents/Competition/DataHackathon/Bus_route_data/Bus_route_data/extracted_vehicle/Day01/038a38e271.csv'
#create_final_points_map(data_path, output_html='final_map.html')


time_range = ('13:00', '13:05')

def plot_all_tracks_final_map(input_dir, output_html="final_tracks_map.html", lat_col="lat", lon_col="lng", time_col="datetime", time_range=None):
    csv_files = glob.glob(f"{input_dir}/*.csv")
    n_files = len(csv_files)
    # Use a colormap for distinct colors
    cmap = plt.get_cmap('tab20', n_files)
    m = None
    for idx, csv_file in enumerate(csv_files):
        df = pd.read_csv(csv_file)
        if time_range is not None:
            df[time_col] = pd.to_datetime(df[time_col])
            start, end = time_range
            # If time_range is string, convert to time
            if isinstance(start, str):
                start = pd.to_datetime(start).time()
            if isinstance(end, str):
                end = pd.to_datetime(end).time()
            mask = df[time_col].dt.time.between(start, end)
            df = df[mask]
        if df.empty:
            continue
        color = mcolors.to_hex(cmap(idx))
        if m is None:
            m = folium.Map(location=[df[lat_col].mean(), df[lon_col].mean()], zoom_start=14)
        folium.PolyLine(
            list(zip(df[lat_col], df[lon_col])),
            color=color,
            weight=3,
            opacity=0.8,
            tooltip=csv_file.split('/')[-1]
        ).add_to(m)
        # Optionally, mark the final point
        folium.CircleMarker(
            location=[df[lat_col].iloc[-1], df[lon_col].iloc[-1]],
            radius=5,
            color=color,
            fill=True,
            fill_opacity=0.9,
            popup=f"End: {csv_file.split('/')[-1]}"
        ).add_to(m)
    if m is not None:
        m.save(output_html)
        print(f"Final tracks map saved to {output_html}")
    else:
        print("No CSV files found in directory.")
        
        
def kmeans_cluster(input_dir=INP_DIR, time_col="datetime", lat_col="lat", lon_col="lng", time_range=None, n_clusters=3, output_html="kmeans_bottleneck_map.html"):
    csv_files = glob.glob(f"{input_dir}/*.csv")
    all_points = []
    track_points = []  # To keep track of which points belong to which vehicle
    for idx, csv_file in enumerate(csv_files):
        df = pd.read_csv(csv_file)
        if time_range is not None:
            df[time_col] = pd.to_datetime(df[time_col])
            start, end = time_range
            if isinstance(start, str):
                start = pd.to_datetime(start).time()
            if isinstance(end, str):
                end = pd.to_datetime(end).time()
            mask = df[time_col].dt.time.between(start, end)
            df = df[mask]
    
        if not df.empty:
            pts = df[[lat_col, lon_col]].values
            # Only use the last point in the time range for each vehicle
    
            last_pt = pts[-1].reshape(1, -1)
            all_points.append(last_pt)
            track_points.append((pts, idx))
    
    if not all_points:
        print("No data in the specified time range.")
        return
    
    
    
    X = np.vstack(all_points)
    # Run KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_
    # Use a colormap for distinct colors for each vehicle
    n_tracks = len(track_points)
    cmap = plt.get_cmap('tab20', n_tracks)
    m = folium.Map(location=[X[:,0].mean(), X[:,1].mean()], zoom_start=14)
    # Plot each vehicle's track in a distinct color
    for pts, idx in track_points:
        color = mcolors.to_hex(cmap(idx))
        folium.PolyLine(
            list(map(tuple, pts)),
            color=color,
            weight=3,
            opacity=0.8,
            tooltip=f"Track {idx+1}"
        ).add_to(m)
        # Optionally, mark the final point
        folium.CircleMarker(
            location=[pts[-1,0], pts[-1,1]],
            radius=5,
            color=color,
            fill=True,
            fill_opacity=0.9,
            popup=f"End: Track {idx+1}"
        ).add_to(m)
    # Snap cluster centers to nearest point on a track
    from scipy.spatial import cKDTree
    tree = cKDTree(X)
    for i, center in enumerate(centers):
        dist, idx = tree.query(center)
        snapped = X[idx]
        folium.Marker(
            location=[snapped[0], snapped[1]],
            icon=folium.Icon(color='red', icon='info-sign'),
            popup=f"Cluster {i+1} center"
        ).add_to(m)
    m.save(output_html)
    print(f"KMeans bottleneck map saved to {output_html}")

def dbscan_bottleneck(input_dir=INP_DIR, filter=True, time_col="datetime", lat_col="lat", lon_col="lng", time_range=None, eps=0.0005, min_samples=3, output_html="dbscan_bottleneck_map.html"):
    csv_files = glob.glob(f"{input_dir}/*.csv")
    all_points = []
    vehicle_ids = []
    for idx, csv_file in enumerate(csv_files):
        df = pd.read_csv(csv_file)
        if time_range is not None:
            df[time_col] = pd.to_datetime(df[time_col])
            start, end = time_range
            if isinstance(start, str):
                start = pd.to_datetime(start).time()
            if isinstance(end, str):
                end = pd.to_datetime(end).time()
            mask = df[time_col].dt.time.between(start, end)
            df = df[mask]
        if not df.empty:
            pts = df[[lat_col, lon_col]].values
            # Only use the last point in the time range for each vehicle
            last_pt = pts[-1].reshape(1, -1) 
            #print(last_pt)
            all_points.append(last_pt) 
            vehicle_ids.append(idx)
    if not all_points:
        print("No data in the specified time range.")
        return
    import numpy as np
    X = np.vstack(all_points)
    vehicle_ids = np.array(vehicle_ids)
    # DBSCAN clustering
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    m = folium.Map(location=[X[:,0].mean(), X[:,1].mean()], zoom_start=14)
    # Use a colormap for distinct vehicle tracks
    n_tracks = len(csv_files)
    cmap = plt.get_cmap('tab20', n_tracks)
    # Plot each vehicle's track in a distinct color
    for idx, csv_file in enumerate(csv_files):
        df = pd.read_csv(csv_file)
        if time_range is not None:
            df[time_col] = pd.to_datetime(df[time_col])
            start, end = time_range
            if isinstance(start, str):
                start = pd.to_datetime(start).time()
            if isinstance(end, str):
                end = pd.to_datetime(end).time()
            mask = df[time_col].dt.time.between(start, end)
            df = df[mask]
        if df.empty:
            continue
        color = mcolors.to_hex(cmap(idx))
        folium.PolyLine(
            list(zip(df[lat_col], df[lon_col])),
            color=color,
            weight=3,
            opacity=0.8,
            tooltip=f"Track {idx+1}"
        ).add_to(m)
        folium.CircleMarker(
            location=[df[lat_col].iloc[-1], df[lon_col].iloc[-1]],
            radius=5,
            color=color,
            fill=True,
            fill_opacity=0.9,
            popup=f"End: Track {idx+1}"
        ).add_to(m)
    # Highlight bottleneck clusters (with points from >1 vehicle)
    # Prepare bus stop coordinates as numpy array for fast distance computation
    # Always use 'Lat' and 'Lng' columns for bus stop coordinates
    if 'Lat' in BUSTOP_DF.columns and 'Lng' in BUSTOP_DF.columns:
        bus_stop_df_numeric = BUSTOP_DF[['Lat', 'Lng']].apply(pd.to_numeric, errors='coerce')
        bus_stop_df_numeric = bus_stop_df_numeric.dropna()
        bus_stop_coords = bus_stop_df_numeric.values
    else:
        bus_stop_coords = np.empty((0, 2))
    # Set a threshold in degrees (approx. ~50m: 0.0005 deg, adjust as needed)
    bus_stop_thresh = 0.0005

    # Plot bus stop points as green popup markers
    for stop in bus_stop_coords:
        folium.Marker(
            location=[stop[0], stop[1]],
            icon=folium.Icon(color='green', icon='info-sign'),
            popup='Bus Stop'
        ).add_to(m)

    for cluster_id in set(labels):
        if cluster_id == -1:
            continue
        cluster_points = X[labels == cluster_id]
        cluster_vehicles = vehicle_ids[labels == cluster_id]
    
        if len(set(cluster_vehicles)) > 1:
            # Bottleneck: mark cluster center
            center = cluster_points.mean(axis=0)
            is_near_bus_stop = False
            if filter and bus_stop_coords is not None and len(bus_stop_coords) > 0:
                # Compute distance to all bus stops (Euclidean in lat/lon degrees)
                dists = np.linalg.norm(bus_stop_coords - center, axis=1)
                if np.any(dists < bus_stop_thresh):
                    is_near_bus_stop = True
            if not is_near_bus_stop:
                folium.Marker(
                    location=[center[0], center[1]],
                    icon=folium.Icon(color='red', icon='info-sign'),
                    popup=f"Bottleneck cluster {cluster_id}"
                ).add_to(m)
    m.save(output_html)
    print(f"DBSCAN bottleneck map saved to {output_html}")

# Example usage:

dbscan_bottleneck(time_range=("7:00", "7:30"), eps=0.0001, min_samples=3, filter=True)

#kmeans_cluster(time_range=("7:9", "7:10"), n_clusters=4)

def plot_all_tracks_last_point(input_dir, output_html="final_tracks_last_point_map.html", lat_col="lat", lon_col="lng", time_col="datetime", time_range=None):
    csv_files = glob.glob(f"{input_dir}/*.csv")
    n_files = len(csv_files)
    cmap = plt.get_cmap('tab20', n_files)
    m = None
    for idx, csv_file in enumerate(csv_files):
        df = pd.read_csv(csv_file)
        if time_range is not None:
            df[time_col] = pd.to_datetime(df[time_col])
            start, end = time_range
            if isinstance(start, str):
                start = pd.to_datetime(start).time()
            if isinstance(end, str):
                end = pd.to_datetime(end).time()
            mask = df[time_col].dt.time.between(start, end)
            df = df[mask]
        if df.empty:
            continue
        color = mcolors.to_hex(cmap(idx))
        if m is None:
            m = folium.Map(location=[df[lat_col].mean(), df[lon_col].mean()], zoom_start=14)
        folium.PolyLine(
            list(zip(df[lat_col], df[lon_col])),
            color=color,
            weight=3,
            opacity=0.8,
            tooltip=csv_file.split('/')[-1]
        ).add_to(m)
        # Mark the last point in the time range
        folium.CircleMarker(
            location=[df[lat_col].iloc[-1], df[lon_col].iloc[-1]],
            radius=6,
            color=color,
            fill=True,
            fill_opacity=1.0,
            popup=f"End: {csv_file.split('/')[-1]}"
        ).add_to(m)
    if m is not None:
        m.save(output_html)
        print(f"Final tracks (last point) map saved to {output_html}")
    else:
        print("No CSV files found in directory.")

# Example usage:
#plot_all_tracks_last_point(INP_DIR, time_range=("7:00", "7:01"))
