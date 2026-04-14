"""
Seismic Event Fetcher with Phase Labeling

This script downloads continuous seismic data around earthquake events and labels
each sample with phase information (noise, P-wave, S-wave, post-event) for use
with the NLPSA phase space algorithm.

Features:
1. Finds station coordinates from IRIS
2. Searches for earthquakes near stations
3. Estimates phase arrival times using TauP ray tracing
4. Downloads continuous data (1 hour pre-event + post-event buffer)
5. Labels every sample with is_event, phase, and metadata
6. Saves to CSV format compatible with NLPSA algorithms

Usage:
    python seismic_event_fetcher.py --station GUAP6 --network NP \
        --min-magnitude 4.0 --max-magnitude 7.0 \
        --start-date 2020-01-01 --end-date 2020-12-31 \
        --max-distance 500
"""

import argparse
import warnings
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.taup import TauPyModel
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
import json

# Suppress ObsPy warnings
warnings.filterwarnings('ignore', category=UserWarning)


def log_run_history(mode: str, params: dict, history_file) -> None:
    """Append a run entry to run_history.txt."""
    from datetime import date
    today = date.today().strftime("%Y-%m-%d")
    history_file = Path(history_file)

    lines = [f"=== {mode} Run: {today} ===\n"]

    if mode == "Event":
        lines.append(
            f"station={params['station']} network={params['network']} "
            f"start={params['start']} end={params['end']}\n"
        )
        lines.append(
            f"min-mag={params['min_mag']} max-mag={params['max_mag']} "
            f"max-distance={params['max_distance']} "
            f"pre-event-minutes={params['pre_event_minutes']}\n"
        )
        lines.append(
            f"purpose=event_files target={params['max_events']}_event\n"
        )
    else:  # Noise
        lines.append(
            f"station={params['station']} network={params['network']} "
            f"non-event-start={params['non_event_start']}\n"
        )
        lines.append(
            f"duration-minutes={params['duration_minutes']} "
            f"spacing-days={params['spacing_days']}\n"
        )
        lines.append(
            f"purpose=noise_files target={params['num_windows']}_non_event\n"
        )

    lines.append("\n")

    with open(history_file, "a") as f:
        f.writelines(lines)


class SeismicEventFetcher:
    """Fetches and labels seismic event data with phase information."""

    def __init__(self, station: str, network: str = "*", location: str = "*", channel: str = "HH*", data_center: str = "IRIS"):
        """
        Initialize the fetcher.

        Args:
            station: Station code (e.g., 'GUAP6')
            network: Network code (e.g., 'NP')
            location: Location code (default: '*' for any)
            channel: Channel code (default: 'HH*' for broadband high-gain)
            data_center: FDSN data center (default: 'IRIS')
        """
        self.station = station
        self.network = network
        self.location = location
        self.channel = channel
        self.data_center = data_center

        # Initialize clients
        self.client = Client(data_center)
        self.taup_model = TauPyModel(model="iasp91")

        # Station coordinates (will be fetched)
        self.station_lat = None
        self.station_lon = None
        self.station_elevation = None

        # Phase velocity estimates (km/s) for fallback
        self.p_wave_velocity = 6.0  # P-wave velocity
        self.s_wave_velocity = 3.5  # S-wave velocity

        print(f"Initialized SeismicEventFetcher for {network}.{station}")

    def get_station_coordinates(self) -> Tuple[float, float, float]:
        """
        Fetch station coordinates from IRIS.

        Returns:
            Tuple of (latitude, longitude, elevation)
        """
        print(f"Fetching coordinates for station {self.network}.{self.station}...")

        try:
            inventory = self.client.get_stations(
                network=self.network,
                station=self.station,
                level="station"
            )

            station_info = inventory[0][0]
            self.station_lat = station_info.latitude
            self.station_lon = station_info.longitude
            self.station_elevation = station_info.elevation

            print(f"Station location: {self.station_lat:.4f}°N, {self.station_lon:.4f}°E, "
f"Elevation: {self.station_elevation:.1f}m")

            return self.station_lat, self.station_lon, self.station_elevation

        except Exception as e:
            raise ValueError(f"Could not fetch station coordinates: {e}")

    def search_earthquakes(self, start_date: str, end_date: str, min_magnitude: float, max_magnitude: float, max_distance_km: float) -> List[Dict]:
        """
        Search for earthquakes near the station.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            min_magnitude: Minimum magnitude
            max_magnitude: Maximum magnitude
            max_distance_km: Maximum distance from station (km)

        Returns:
            List of earthquake event dictionaries
        """
        if self.station_lat is None:
            self.get_station_coordinates()

        # Convert to UTCDateTime
        starttime = UTCDateTime(start_date)
        endtime = UTCDateTime(end_date)

        # Convert distance to degrees
        max_radius = kilometers2degrees(max_distance_km)

        print(f"\nSearching for earthquakes:")
        print(f"  Date range: {start_date} to {end_date}")
        print(f"  Magnitude: {min_magnitude} - {max_magnitude}")
        print(f"  Max distance: {max_distance_km} km ({max_radius:.2f}°)")

        try:
            catalog = self.client.get_events(
                starttime=starttime,
                endtime=endtime,
                minmagnitude=min_magnitude,
                maxmagnitude=max_magnitude,
                latitude=self.station_lat,
                longitude=self.station_lon,
                maxradius=max_radius
            )

            events = []
            for event in catalog:
                origin = event.preferred_origin() or event.origins[0]
                magnitude = event.preferred_magnitude() or event.magnitudes[0]

                # Calculate distance
                distance_m, azimuth, back_azimuth = gps2dist_azimuth(
                    self.station_lat, self.station_lon,
                    origin.latitude, origin.longitude
                )
                distance_km = distance_m / 1000.0
                distance_deg = kilometers2degrees(distance_km)

                event_info = {
                    'origin_time': origin.time,
                    'latitude': origin.latitude,
                    'longitude': origin.longitude,
                    'depth_km': origin.depth / 1000.0 if origin.depth else 0.0,
                    'magnitude': magnitude.mag,
                    'magnitude_type': magnitude.magnitude_type,
                    'distance_km': distance_km,
                    'distance_deg': distance_deg,
                    'azimuth': azimuth,
                    'back_azimuth': back_azimuth
                }
                events.append(event_info)

            print(f"Found {len(events)} earthquake(s)")

            return events

        except Exception as e:
            print(f"Error searching for earthquakes: {e}")
            return []

    def estimate_phase_arrivals(self, event: Dict) -> Dict[str, float]:
        """
        Estimate P-wave, S-wave, and coda arrival times.

        Args:
            event: Event dictionary with earthquake information

        Returns:
            Dictionary with arrival times relative to origin time (seconds)
        """
        arrivals = {}

        try:
            # Use TauP for accurate ray tracing
            arrivals_taup = self.taup_model.get_travel_times(
                source_depth_in_km=event['depth_km'],
                distance_in_degree=event['distance_deg'],
                phase_list=["p", "P", "s", "S"]
            )

            # Extract P and S arrivals
            p_time = None
            s_time = None

            for arrival in arrivals_taup:
                phase_name = arrival.name.lower()
                if phase_name in ['p', 'P'] and p_time is None:
                    p_time = arrival.time
                elif phase_name in ['s', 'S'] and s_time is None:
                    s_time = arrival.time

            if p_time:
                arrivals['p_wave'] = p_time
            if s_time:
                arrivals['s_wave'] = s_time

            print(f"  TauP: P-wave={p_time:.2f}s, S-wave={s_time:.2f}s" if p_time else "  TauP failed")

        except Exception as e:
            print(f"  TauP failed: {e}")

        # Fallback to simple velocity-based estimation
        if 'p_wave' not in arrivals or 's_wave' not in arrivals:
            distance_km = event['distance_km']
            p_time_fallback = distance_km / self.p_wave_velocity
            s_time_fallback = distance_km / self.s_wave_velocity

            if 'p_wave' not in arrivals:
                arrivals['p_wave'] = p_time_fallback
            if 's_wave' not in arrivals:
                arrivals['s_wave'] = s_time_fallback

            print(f"  Fallback: P-wave={arrivals['p_wave']:.2f}s, S-wave={arrivals['s_wave']:.2f}s")

        # Estimate coda duration (varies with magnitude)
        # Empirical formula: coda ~ 10 * 10^(0.5*M) seconds
        coda_duration = 10 * (10 ** (0.5 * event['magnitude']))
        arrivals['coda_end'] = arrivals['s_wave'] + coda_duration

        return arrivals

    def download_continuous_data(self,
                                 event: Dict,
                                 arrivals: Dict[str, float],
                                 pre_event_minutes: float = 60,
                                 post_event_minutes: float = 10) -> Optional[Dict]:
        """
        Download continuous waveform data around the event.

        Args:
            event: Event dictionary
            arrivals: Phase arrival times (seconds from origin)
            pre_event_minutes: Minutes of data before P-wave arrival
            post_event_minutes: Minutes after coda end

        Returns:
            Dictionary of streams by channel or None if download fails
        """
        origin_time = event['origin_time']
        p_arrival = origin_time + arrivals['p_wave']
        coda_end = origin_time + arrivals['coda_end']

        # Calculate time window
        starttime = p_arrival - (pre_event_minutes * 60)
        endtime = coda_end + (post_event_minutes * 60)

        duration_minutes = (endtime - starttime) / 60

        print(f"  Downloading {duration_minutes:.1f} minutes of data...")
        print(f"    Start: {starttime}")
        print(f"    End: {endtime}")

        try:
            stream = self.client.get_waveforms(
                network=self.network,
                station=self.station,
                location=self.location,
                channel=self.channel,
                starttime=starttime,
                endtime=endtime
            )

            if len(stream) == 0:
                print("  No data available for this time window")
                return None

            # Merge traces and remove gaps
            stream.merge(fill_value='interpolate')

            # Organize by channel
            channel_data = {}
            for trace in stream:
                channel_id = f"{trace.stats.network}.{trace.stats.station}.{trace.stats.location}.{trace.stats.channel}"
                channel_data[channel_id] = trace

            print(f"  Downloaded {len(channel_data)} channel(s): {list(channel_data.keys())}")

            return channel_data

        except Exception as e:
            print(f"  Error downloading data: {e}")
            return None

    def download_noise_data(self,
                            start_date: str,
                            duration_minutes: float = 60) -> Optional[Dict]:
        """
        Download waveform data for a time window (no event context needed).

        Args:
            start_date: Start date/time string (YYYY-MM-DD or UTCDateTime-compatible)
            duration_minutes: Duration of the noise window in minutes

        Returns:
            Dictionary of traces by channel or None if download fails
        """
        starttime = UTCDateTime(start_date)
        endtime = starttime + (duration_minutes * 60)

        print(f"  Downloading {duration_minutes:.1f} minutes of noise data...")
        print(f"    Start: {starttime}")
        print(f"    End: {endtime}")

        try:
            stream = self.client.get_waveforms(
                network=self.network,
                station=self.station,
                location=self.location,
                channel=self.channel,
                starttime=starttime,
                endtime=endtime
            )

            if len(stream) == 0:
                print("  No data available for this time window")
                return None

            stream.merge(fill_value='interpolate')

            channel_data = {}
            for trace in stream:
                channel_id = f"{trace.stats.network}.{trace.stats.station}.{trace.stats.location}.{trace.stats.channel}"
                channel_data[channel_id] = trace

            print(f"  Downloaded {len(channel_data)} channel(s): {list(channel_data.keys())}")

            return channel_data

        except Exception as e:
            print(f"  Error downloading noise data: {e}")
            return None

    def label_samples(self,
                     trace,
                     event: Dict,
                     arrivals: Dict[str, float]) -> pd.DataFrame:
        """
        Label each sample with phase information.

        Args:
            trace: ObsPy trace object
            event: Event dictionary
            arrivals: Phase arrival times

        Returns:
            DataFrame with labeled samples
        """
        origin_time = event['origin_time']
        p_arrival = origin_time + arrivals['p_wave']
        s_arrival = origin_time + arrivals['s_wave']
        coda_end = origin_time + arrivals['coda_end']

        # Extract data
        sampling_rate = trace.stats.sampling_rate
        starttime = trace.stats.starttime
        data = trace.data
        n_samples = len(data)

        # Create timestamp array
        timestamps = [starttime + (i / sampling_rate) for i in range(n_samples)]

        # Initialize labels
        is_event = np.zeros(n_samples, dtype=int)
        phase = np.array(['noise'] * n_samples, dtype=object)

        # Label phases
        for i, ts in enumerate(timestamps):
            if ts < p_arrival:
                phase[i] = 'noise'
                is_event[i] = 0
            elif p_arrival <= ts < s_arrival:
                phase[i] = 'p_wave'
                is_event[i] = 1
            elif s_arrival <= ts < coda_end:
                phase[i] = 's_wave'
                is_event[i] = 1
            else:
                phase[i] = 'post_event'
                is_event[i] = 1

        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': timestamps,
            'amplitude': data,
            'is_event': is_event,
            'phase': phase,
            'network': trace.stats.network,
            'station': trace.stats.station,
            'location': trace.stats.location,
            'channel': trace.stats.channel,
            'sampling_rate': sampling_rate,
            'event_magnitude': event['magnitude'],
            'event_distance_km': event['distance_km'],
            'origin_time': str(origin_time),
            'p_arrival_time': str(p_arrival),
            's_arrival_time': str(s_arrival)
        })

        # Phase statistics
        noise_count = (phase == 'noise').sum()
        p_count = (phase == 'p_wave').sum()
        s_count = (phase == 's_wave').sum()
        post_count = (phase == 'post_event').sum()

        print(f"    Labeled {n_samples} samples:")
        print(f"      Noise: {noise_count} ({noise_count/n_samples*100:.1f}%)")
        print(f"      P-wave: {p_count} ({p_count/n_samples*100:.1f}%)")
        print(f"      S-wave: {s_count} ({s_count/n_samples*100:.1f}%)")
        print(f"      Post-event: {post_count} ({post_count/n_samples*100:.1f}%)")

        return df

    def label_noise_samples(self, trace) -> pd.DataFrame:
        """
        Label all samples as noise (no event context).

        Args:
            trace: ObsPy trace object

        Returns:
            DataFrame with all samples labeled as noise
        """
        sampling_rate = trace.stats.sampling_rate
        starttime = trace.stats.starttime
        data = trace.data
        n_samples = len(data)

        timestamps = [starttime + (i / sampling_rate) for i in range(n_samples)]

        df = pd.DataFrame({
            'timestamp': timestamps,
            'amplitude': data,
            'is_event': 0,
            'phase': 'noise',
            'network': trace.stats.network,
            'station': trace.stats.station,
            'location': trace.stats.location,
            'channel': trace.stats.channel,
            'sampling_rate': sampling_rate,
            'event_magnitude': 0.0,
            'event_distance_km': 0.0,
            'origin_time': '',
            'p_arrival_time': '',
            's_arrival_time': ''
        })

        print(f"    Labeled {n_samples} samples as noise")

        return df

    def process_event(self,
                     event: Dict,
                     output_dir: Path,
                     pre_event_minutes: float = 60,
                     post_event_minutes: float = 10) -> bool:
        """
        Process a single earthquake event.

        Args:
            event: Event dictionary
            output_dir: Output directory for CSV files
            pre_event_minutes: Minutes before P-wave
            post_event_minutes: Minutes after coda

        Returns:
            True if successful, False otherwise
        """
        origin_time = event['origin_time']
        time_str = origin_time.strftime('%Y-%m-%d_%H-%M-%S')
        mag_str = f"M{event['magnitude']:.1f}"
        event_label = f"{time_str}_{mag_str}"

        # Skip if already downloaded
        event_dir = output_dir / f"{event_label}_event"
        if event_dir.exists() and any(event_dir.glob("*.csv")):
            print(f"\n  Already downloaded, skipping: {event_dir}")
            return True

        print(f"\nProcessing event {event_label}:")
        print(f"  Magnitude: {event['magnitude']} {event['magnitude_type']}")
        print(f"  Distance: {event['distance_km']:.1f} km")
        print(f"  Origin: {origin_time}")

        # Estimate phase arrivals
        arrivals = self.estimate_phase_arrivals(event)

        # Download data
        channel_data = self.download_continuous_data(
            event, arrivals, pre_event_minutes, post_event_minutes
        )

        if channel_data is None:
            return False

        # Create event directory
        event_dir.mkdir(parents=True, exist_ok=True)

        # Process each channel
        for channel_id, trace in channel_data.items():
            print(f"  Processing channel {channel_id}...")

            # Label samples
            df = self.label_samples(trace, event, arrivals)

            # Save to CSV
            csv_filename = f"{channel_id}_{time_str}_event.csv"
            csv_path = event_dir / csv_filename
            df.to_csv(csv_path, index=False)
            print(f"    Saved to {csv_path}")

        # Save event metadata
        metadata = {
            'event': event,
            'arrivals': arrivals,
            'station': {
                'network': self.network,
                'station': self.station,
                'latitude': self.station_lat,
                'longitude': self.station_lon,
                'elevation': self.station_elevation
            }
        }

        metadata_path = event_dir / f"metadata_{time_str}_event.json"
        with open(metadata_path, 'w') as f:
            # Convert UTCDateTime to string for JSON serialization
            metadata_json = metadata.copy()
            metadata_json['event'] = {k: (str(v) if k == 'origin_time' else v)
                                      for k, v in metadata['event'].items()}
            json.dump(metadata_json, f, indent=2)

        print(f"  Saved metadata to {metadata_path}")

        return True

    def process_non_event(self,
                          start_date: str,
                          output_dir: Path,
                          duration_minutes: float = 60) -> bool:
        """
        Process a non-event noise window.

        Args:
            start_date: Start date/time string
            output_dir: Output directory for CSV files
            duration_minutes: Duration of noise window in minutes

        Returns:
            True if successful, False otherwise
        """
        starttime = UTCDateTime(start_date)
        time_str = starttime.strftime('%Y-%m-%d_%H-%M-%S')

        # Skip if already downloaded
        non_event_dir = output_dir / f"{time_str}_non_event"
        if non_event_dir.exists() and any(non_event_dir.glob("*.csv")):
            print(f"\n  Already downloaded, skipping: {non_event_dir}")
            return True

        print(f"\nProcessing non-event noise window:")
        print(f"  Start: {starttime}")
        print(f"  Duration: {duration_minutes:.1f} minutes")

        # Download noise data
        channel_data = self.download_noise_data(start_date, duration_minutes)

        if channel_data is None:
            return False

        # Create non-event directory
        non_event_dir.mkdir(parents=True, exist_ok=True)

        # Process each channel
        for channel_id, trace in channel_data.items():
            print(f"  Processing channel {channel_id}...")

            df = self.label_noise_samples(trace)

            csv_filename = f"{channel_id}_{time_str}_non_event.csv"
            csv_path = non_event_dir / csv_filename
            df.to_csv(csv_path, index=False)
            print(f"    Saved to {csv_path}")

        # Save metadata
        metadata = {
            'type': 'non_event',
            'start_time': str(starttime),
            'duration_minutes': duration_minutes,
            'station': {
                'network': self.network,
                'station': self.station,
                'latitude': self.station_lat,
                'longitude': self.station_lon,
                'elevation': self.station_elevation
            }
        }

        metadata_path = non_event_dir / f"metadata_{time_str}_non_event.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"  Saved metadata to {metadata_path}")

        return True

    def fetch_events(self,
                    start_date: str,
                    end_date: str,
                    min_magnitude: float,
                    max_magnitude: float,
                    max_distance_km: float,
                    output_dir: str = "seismic_events",
                    pre_event_minutes: float = 60,
                    post_event_minutes: float = 10,
                    max_events: Optional[int] = None) -> None:
        """
        Main method to fetch and process earthquake events.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            min_magnitude: Minimum magnitude
            max_magnitude: Maximum magnitude
            max_distance_km: Maximum distance from station (km)
            output_dir: Output directory for results
            pre_event_minutes: Minutes before P-wave
            post_event_minutes: Minutes after coda
            max_events: Maximum number of events to process (None for all)
        """
        print("="*80)
        print("SEISMIC EVENT FETCHER WITH PHASE LABELING")
        print("="*80)

        # Get station coordinates
        self.get_station_coordinates()

        # Search for earthquakes
        events = self.search_earthquakes(
            start_date, end_date, min_magnitude, max_magnitude, max_distance_km
        )

        if not events:
            print("\nNo earthquakes found. Downloading noise data instead...")
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            if self.process_non_event(start_date, output_path, pre_event_minutes):
                print(f"\nNoise data saved to {output_path.absolute()}")
            else:
                print("\nFailed to download noise data.")
            return

        # Limit number of events if specified
        if max_events and len(events) > max_events:
            print(f"\nLimiting to {max_events} events (out of {len(events)} found)")
            events = events[:max_events]

        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Process each event
        successful = 0
        failed = 0

        for i, event in enumerate(events, 1):
            print(f"\n{'='*80}")
            print(f"Event {i}/{len(events)}")
            print(f"{'='*80}")

            if self.process_event(event, output_path, pre_event_minutes, post_event_minutes):
                successful += 1
            else:
                failed += 1

        # Summary
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print(f"Total events found: {len(events)}")
        print(f"Successfully processed: {successful}")
        print(f"Failed: {failed}")
        print(f"Output directory: {output_path.absolute()}")
        print("="*80)

        history_file = Path(__file__).parent.parent / "run_history.txt"
        log_run_history("Event", {
            'station': self.station,
            'network': self.network,
            'start': start_date,
            'end': end_date,
            'min_mag': min_magnitude,
            'max_mag': max_magnitude,
            'max_distance': max_distance_km,
            'pre_event_minutes': pre_event_minutes,
            'max_events': max_events if max_events is not None else len(events),
        }, history_file)

    def fetch_non_events(
        self,
        start_date: str,
        num_windows: int,
        duration_minutes: float,
        spacing_days: int,
        output_dir: str,
        history_file=None,
    ) -> None:
        """Download N pure-noise windows, spaced spacing_days apart."""
        print("=" * 80)
        print("SEISMIC EVENT FETCHER — NOISE-ONLY MODE")
        print("=" * 80)

        self.get_station_coordinates()

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        current_dt = UTCDateTime(start_date)
        successful = 0

        for i in range(num_windows):
            current_date = current_dt.strftime("%Y-%m-%d")
            print(f"\n{'=' * 80}")
            print(f"Non-event window {i + 1}/{num_windows}  start={current_date}")
            print(f"{'=' * 80}")

            if self.process_non_event(current_date, output_path, duration_minutes):
                successful += 1

            current_dt += spacing_days * 86400

        print(f"\nCompleted: {successful}/{num_windows} windows downloaded")
        print(f"Output directory: {output_path.absolute()}")

        if history_file is None:
            history_file = Path(__file__).parent.parent / "run_history.txt"

        log_run_history("Noise", {
            'station': self.station,
            'network': self.network,
            'non_event_start': start_date,
            'num_windows': num_windows,
            'duration_minutes': duration_minutes,
            'spacing_days': spacing_days,
        }, history_file)


def main():
    parser = argparse.ArgumentParser(
        description="Fetch seismic events with phase labeling for NLPSA analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Station parameters
    parser.add_argument('--station', type=str, required=True, help='Station code (e.g., GUAP6)')
    parser.add_argument('--network', type=str, default='*', help='Network code (e.g., NP)')
    parser.add_argument('--location', type=str, default='*', help='Location code')
    parser.add_argument('--channel', type=str, default='HH*', help='Channel code (e.g., HH* for all broadband channels)')

    # Search parameters
    parser.add_argument('--start-date', type=str, default=None, help='Start date (YYYY-MM-DD). Required for event mode.')
    parser.add_argument('--end-date', type=str, default=None, help='End date (YYYY-MM-DD). Required for event mode.')
    parser.add_argument('--min-magnitude', type=float, default=4.0, help='Minimum earthquake magnitude')
    parser.add_argument('--max-magnitude', type=float, default=7.0, help='Maximum earthquake magnitude')
    parser.add_argument('--max-distance', type=float, default=500, help='Maximum distance from station (km)')

    # Data window parameters
    parser.add_argument('--pre-event-minutes', type=float, default=60, help='Minutes of data before P-wave arrival')
    parser.add_argument('--post-event-minutes', type=float, default=10, help='Minutes of data after coda end')

    # Output parameters
    parser.add_argument('--output-dir', type=str, default='csv/raw_files/unprocessed', help='Output directory for CSV files')
    parser.add_argument('--max-events', type=int, default=None, help='Maximum number of events to process (None for all)')

    # Data center
    parser.add_argument('--data-center', type=str, default='IRIS', help='FDSN data center (IRIS, USGS, etc.)')

    # Non-event mode arguments
    parser.add_argument('--non-events-only', type=int, default=None,
                        help='Download N noise-only windows (skips earthquake search)')
    parser.add_argument('--non-event-start', type=str, default=None,
                        help='Start date for non-event windows (YYYY-MM-DD). Required with --non-events-only')
    parser.add_argument('--non-event-duration-minutes', type=float, default=120,
                        help='Duration of each noise window in minutes (default: 120)')
    parser.add_argument('--non-event-spacing-days', type=int, default=7,
                        help='Days between successive noise window start times (default: 7)')

    args = parser.parse_args()

    fetcher = SeismicEventFetcher(
        station=args.station,
        network=args.network,
        location=args.location,
        channel=args.channel,
        data_center=args.data_center
    )

    if args.non_events_only is not None:
        if args.non_event_start is None:
            parser.error("--non-event-start is required when using --non-events-only")
        fetcher.fetch_non_events(
            start_date=args.non_event_start,
            num_windows=args.non_events_only,
            duration_minutes=args.non_event_duration_minutes,
            spacing_days=args.non_event_spacing_days,
            output_dir=args.output_dir,
        )
    else:
        if args.start_date is None or args.end_date is None:
            parser.error("--start-date and --end-date are required for event mode")
        fetcher.fetch_events(
            start_date=args.start_date,
            end_date=args.end_date,
            min_magnitude=args.min_magnitude,
            max_magnitude=args.max_magnitude,
            max_distance_km=args.max_distance,
            output_dir=args.output_dir,
            pre_event_minutes=args.pre_event_minutes,
            post_event_minutes=args.post_event_minutes,
            max_events=args.max_events,
        )


if __name__ == "__main__":
    main()
