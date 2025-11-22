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


DayName = 'Day30'
INP_DIR = f'/Users/cybercs/Documents/Competition/DataHackathon/Bus_route_data/Bus_route_data/extracted_vehicle/{DayName}'
BUSTOP_CSV = r'/Users/cybercs/Documents/Competition/DataHackathon/Bus_route_data/Bus_route_data/bus_stop.csv'

BUSTOP_DF = pd.read_csv(BUSTOP_CSV)



# Animated time-slider map with DBSCAN clustering and filtering at each time step
def animated_tracks_with_clusters(
    input_dir=INP_DIR,
    bustop_csv=BUSTOP_CSV,
    time_col="datetime",
    lat_col="lat",
    lon_col="lng",
    eps=0.0005,
    min_samples=3,
    output_html="animated_tracks_clusters.html",
    time_step_seconds=60
):
    import os
    import json
    from datetime import datetime, timedelta

    # Load all vehicle data
    csv_files = glob.glob(f"{input_dir}/*.csv")
    vehicle_dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col)
        vehicle_dfs.append(df)
    if not vehicle_dfs:
        print("No vehicle data found.")
        return

    # Get global time range
    min_time = min(df[time_col].min() for df in vehicle_dfs)
    max_time = max(df[time_col].max() for df in vehicle_dfs)

    # Prepare bus stop coordinates
    bustop_df = pd.read_csv(bustop_csv)
    if 'Lat' in bustop_df.columns and 'Lng' in bustop_df.columns:
        bustop_coords = bustop_df[['Lat', 'Lng']].apply(pd.to_numeric, errors='coerce').dropna().values
    else:
        bustop_coords = np.empty((0, 2))
    bus_stop_thresh = 0.005

    # Prepare time steps
    time_steps = []
    t = min_time
    while t <= max_time:
        time_steps.append(t)
        t += timedelta(seconds=time_step_seconds)

    # Build features for TimestampedGeoJson
    features = []
    n_vehicles = len(vehicle_dfs)
    cmap = plt.get_cmap('tab20', n_vehicles)
    
    # Add path segments with their actual timestamps so they accumulate
    for i, df in enumerate(vehicle_dfs):
        color = mcolors.to_hex(cmap(i))
        # Add path segments between consecutive points
        for idx in range(len(df) - 1):
            point1 = df.iloc[idx]
            point2 = df.iloc[idx + 1]
            segment_coords = [
                [point1[lon_col], point1[lat_col]],
                [point2[lon_col], point2[lat_col]]
            ]
            # Use the timestamp of the second point so the segment appears when reached
            segment_time = point2[time_col]
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": segment_coords},
                "properties": {
                    "time": segment_time.isoformat(),
                    "style": {"color": color, "weight": 3, "opacity": 0.8},
                    "popup": f"Track {i+1}"
                }
            })
    
    for t in time_steps:
        # Get last point for each vehicle up to this time
        last_points = []
        for i, df in enumerate(vehicle_dfs):
            df_t = df[df[time_col] <= t]
            if not df_t.empty:
                last_row = df_t.iloc[-1]
                last_points.append((last_row[lat_col], last_row[lon_col]))
                
                # Add vehicle last point (current position)
                color = mcolors.to_hex(cmap(i))
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [last_row[lon_col], last_row[lat_col]]},
                    "properties": {
                        "time": t.isoformat(),
                        "icon": "circle",
                        "iconstyle": {"color": color, "fillColor": color, "radius": 5},
                        "popup": f"Vehicle {i+1}"
                    }
                })
        
        if not last_points:
            continue
        X = np.array(last_points)
        # DBSCAN clustering
        if len(X) >= min_samples:
            db = DBSCAN(eps=eps, min_samples=min_samples)
            labels = db.fit_predict(X)
        else:
            labels = np.array([-1]*len(X))
        
        # Add bottleneck clusters (filtered, only appear at this specific time)
        # Note: TimestampedGeoJson shows all features that have appeared up to current time
        # To make cluster centers frame-specific, we add them only at their detection time
        # They will persist visually, but are only added once when detected
        for cluster_id in set(labels):
            if cluster_id == -1:
                continue
            cluster_points = X[labels == cluster_id]
            if len(cluster_points) > 1:
                center = cluster_points.mean(axis=0)
                # Filter out clusters near bus stops
                is_near_bus_stop = False
                if bustop_coords is not None and len(bustop_coords) > 0:
                    dists = np.linalg.norm(bustop_coords - center, axis=1)
                    if np.any(dists < bus_stop_thresh):
                        is_near_bus_stop = True
                if not is_near_bus_stop:
                    # Add cluster center at this specific time
                    # Use a unique identifier in popup to track it
                    features.append({
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [center[1], center[0]]},
                        "properties": {
                            "time": t.isoformat(),
                            "icon": "circle",
                            "iconstyle": {"color": "red", "fillColor": "red", "radius": 8},
                            "popup": f"Bottleneck cluster at {t.strftime('%H:%M:%S')}"
                        }
                    })

    # Center map
    center_lat = np.mean([df[lat_col].mean() for df in vehicle_dfs])
    center_lon = np.mean([df[lon_col].mean() for df in vehicle_dfs])
    m = folium.Map(location=[center_lat, center_lon], zoom_start=14)
    
    # Add bus stops as static markers (always visible, not part of animation)
    for stop in bustop_coords:
        folium.CircleMarker(
            location=[stop[0], stop[1]],
            radius=6,
            color='green',
            fill=True,
            fillColor='green',
            fillOpacity=0.8,
            popup='Bus Stop'
        ).add_to(m)
    
    TimestampedGeoJson({
        "type": "FeatureCollection",
        "features": features,
    }, period=f"PT{time_step_seconds}S", add_last_point=True, auto_play=True, loop=False, max_speed=1, loop_button=True, date_options='YYYY-MM-DD HH:mm:ss', time_slider_drag_update=True).add_to(m)
    m.save(output_html)
    print(f"Animated map with clusters saved to {output_html}")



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
    bus_stop_thresh = 0.005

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


# Example usage for animated minute-by-minute visualization:
if __name__ == "__main__":
    INP_DIR = f'/Users/cybercs/Documents/Competition/DataHackathon/Bus_route_data/Bus_route_data/extracted_vehicle/Day30'
    BUSTOP_CSV = r'/Users/cybercs/Documents/Competition/DataHackathon/Bus_route_data/Bus_route_data/bus_stop.csv'
    animated_tracks_with_clusters(
        input_dir=INP_DIR,
        bustop_csv=BUSTOP_CSV,
        time_step_seconds=3600,  # 1 minute per frame
        output_html="animated_tracks_clusters.html"
    )


