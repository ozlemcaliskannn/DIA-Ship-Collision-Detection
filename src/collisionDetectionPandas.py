
"""
Data Integration and Large-scale Analysis Exercise 2026/2027
Technische Universitaet Berlin

@author{ywcb00}

Adapted from Robertas Jurkus et al.
https://github.com/RobJur/rnn-vessels-trajectory-prediction
https://doi.org/10.1016/j.engappai.2023.106448
"""

import glob
import multiprocessing as mp
import numpy as np
import pandas as pd
from pyproj import Geod


RESAMPLE_FREQUENCY = '60s'
DISTANCE_THRESHOLD = 100 # meters
LOOKAHEAD_TIME = pd.Timedelta(5 * 60, "sec")

def loadData() -> pd.DataFrame:
    # === Data Loading ===
    # Path to the data (folders)
    path = ['data']
    print(f'=== Reading AIS data from the following paths: {", ".join(path)} ===')
    frames = []
    for p in path:
        # Get data file names
        allFiles = glob.glob(p + "/*.csv")
        for filename in allFiles:
            dfFile = pd.read_csv(filename, header=0, sep=',', index_col=None)
            frames.append(dfFile)
    # Concatenate all data into one DataFrame
    data = pd.concat(frames)
    return data

def preprocess(data: pd.DataFrame) -> pd.DataFrame:
    # === Data Transformations ===
    print(f'=== Transforming the data (i.e., feature selection, resampling, etc.) ===')
    # select interested features
    data = data[["MMSI", "# Timestamp", "Longitude", "Latitude", "SOG", "Heading"]]
    data = data.dropna()
    data = data.drop_duplicates()
    data['DateTime'] = pd.to_datetime(data['# Timestamp'])
    # resample the data with the specified frequency
    data = data.groupby("MMSI").apply(lambda dfGroup: dfGroup.drop_duplicates(subset=['DateTime'])
            .set_index("DateTime").resample(RESAMPLE_FREQUENCY).nearest(limit=1).dropna(how='all')
        ).drop_duplicates().reset_index(drop=True)
    # retain original timestamp as datetime type
    data['DateTime'] = pd.to_datetime(data['# Timestamp'])
    data = data.drop_duplicates() # resampling strategy 'nearest' might duplicate entries

    data.sort_values(["MMSI", "DateTime"], inplace=True)
    lookaheadTimesList = list()
    for idx, (vIdx, vessel) in enumerate(data.iterrows()):
        lookaheadTime = LOOKAHEAD_TIME
        if(idx < (data.shape[0] - 1) and vessel["MMSI"] == data.iloc[idx+1]["MMSI"]):
            reportDiffTime = data.iloc[idx+1]["DateTime"] - vessel["DateTime"]
            lookaheadTime = min(lookaheadTime, reportDiffTime)
        lookaheadTimesList.append(lookaheadTime)
    data["LookaheadTime"] = lookaheadTimesList

    return data

def getData() -> pd.DataFrame:
    data = loadData()
    data = preprocess(data)
    return data

# convert knots to meters per second
def ktsToMps(velocityKnots):
    return velocityKnots * 1_852 / (60 * 60)

geod = Geod(ellps='WGS84', proj="utm", zone=33)
def getFuturePosition(p, azi, dist):
    futLon, futLat, bckAzi = geod.fwd(p[0], p[1], azi, dist)
    return np.array([futLon, futLat])

def distanceBetweenCoordinates(thisPos, thatPos):
    azi12, azi21, dist = geod.inv(thisPos[0], thisPos[1], thatPos[0], thatPos[1])
    return dist

def checkCollision(vesselA, vesselB):
    if(vesselA["MMSI"] == vesselB["MMSI"]):
        return None # avoid detecting self-collisions (A -> A)
    if(vesselA["SOG"] == 0 and vesselB["SOG"] == 0):
        return None # not moving vessels are not in a collision situation

    # coordinate positions of both vessels
    a1 = np.array([vesselA["Longitude"], vesselA["Latitude"]])
    b1 = np.array([vesselB["Longitude"], vesselB["Latitude"]])

    # get change in position after one second
    at = getFuturePosition(a1, vesselA["Heading"], ktsToMps(vesselA["SOG"])) - a1
    bt = getFuturePosition(b1, vesselB["Heading"], ktsToMps(vesselB["SOG"])) - b1
    # minimum and maximum time bounds to consider
    t0 = max(vesselA["DateTime"], vesselB["DateTime"])
    t1 = min(vesselA["DateTime"] + vesselA["LookaheadTime"], vesselB["DateTime"] + vesselB["LookaheadTime"])
    if(t1 < t0):
        return None # no collision during considered time range
    # positions at time t0
    a0 = a1 + at * (t0 - vesselA["DateTime"]).total_seconds()
    b0 = b1 + bt * (t0 - vesselB["DateTime"]).total_seconds()
    with np.errstate(divide='ignore', invalid='ignore'):
        # obtain time of minimum distance (in seconds from t0)
        # adapted from https://codepen.io/sveinatle/pen/OPqLKE
        mintime = -(a0[0]*at[0] - at[0]*b0[0] - (a0[0]-b0[0])*bt[0] + a0[1]*at[1] - at[1]*b0[1] - (a0[1]-b0[1])*bt[1]) / np.sum(np.power(at - bt, 2))
    # vessels sail parallel to each other
    if(np.isnan(mintime)):
        mintime = 0
    elif(np.isinf(mintime)):
        mintime = (t1 - t0).seconds
    mintime = max(mintime, 0) # if minimum distance is in the past, check current state
    mintime = min(mintime, (t1 - t0).seconds) # cap by maximum look ahead time
    # calculate minimum distance between vessels
    mindist = distanceBetweenCoordinates(a0 + (mintime * at), b0 + (mintime * bt))
    return (mindist < DISTANCE_THRESHOLD) # collision detected

def processSingleThreaded(aisData: pd.DataFrame) -> pd.DataFrame:
    # Student task 1.1
    # sorting reports chronologically for early termination
    data = aisData.sort_values(["DateTime", "MMSI"]).to_dict("records")
    collisions = []
    #latitude threshold to avoid missing collisions
    latThreshold = DISTANCE_THRESHOLD / 100000
    # precomputing the time and latitude bounds for each report
    for vessel in data:
        vessel["endTime"] = (
            vessel["DateTime"] + vessel["LookaheadTime"]
        )

        position = np.array([
            vessel["Longitude"], vessel["Latitude"]
        ])

        velocity = ktsToMps(vessel["SOG"])

        nextPosition = getFuturePosition(
            position, vessel["Heading"], velocity
        )

        latChange = nextPosition[1] - position[1]
        seconds = vessel["LookaheadTime"].total_seconds()

        futureLat = position[1] + latChange * seconds

        vessel["minLat"] = min(position[1], futureLat)
        vessel["maxLat"] = max(position[1], futureLat)
    # compare each pair only once
    for i, vesselA in enumerate(data):
        for j in range(i + 1, len(data)):
            vesselB = data[j]
            #reports that come later cannot overlap with the current time interval
            if vesselB["DateTime"] > vesselA["endTime"]:
                break
            #skipping identical vessels and stationary pairs
            if vesselA["MMSI"] == vesselB["MMSI"]:
                continue
            if vesselA["SOG"] == 0 and vesselB["SOG"] == 0:
                continue
            # skip ships that are too far apart in latitude
            if (vesselA["maxLat"] + latThreshold < vesselB["minLat"]
                or vesselB["maxLat"] + latThreshold < vesselA["minLat"]):
                continue
            if checkCollision(vesselA, vesselB):
                a, b = vesselA, vesselB

                # keep vessel pairs in the same MMSI order
                if a["MMSI"] > b["MMSI"]:
                    a, b = b, a

                collisions.append((
                    a["MMSI"], a["DateTime"],
                    b["MMSI"], b["DateTime"]
                ))

    return pd.DataFrame(
        collisions,
        columns=["A.MMSI", "A.DateTime", "B.MMSI", "B.DateTime"]
    )

def partitionData(data: pd.DataFrame, numPartitions: int | None) -> list[pd.DataFrame]:
    # Student task 1.2
    if numPartitions is None:
        # use two partitions based on our benchmark results
        numPartitions = min(2, mp.cpu_count())
    if numPartitions <= 0:
        raise ValueError("numPartitions must be positive")
    if data.empty:
        return []

    data = data.sort_values(["DateTime", "MMSI"]).reset_index(drop=True)

    numPartitions = min(numPartitions, len(data))
    # balance the number of reports across partitions
    boundaries = np.linspace(
        0, len(data), numPartitions + 1, dtype=int
    )

    partitions = []

    for i in range(numPartitions):
        start = boundaries[i]
        end = boundaries[i + 1]
        # extend partitions to avoid missing collisions at boundaries
        endTime = data.iloc[end - 1]["DateTime"] + LOOKAHEAD_TIME
        # include reports exactly at the end of the lookahead period
        overlapEnd = data["DateTime"].searchsorted(
            endTime, side="right"
        )
        partition = data.iloc[start:overlapEnd].copy()
        partitions.append(partition)

    return partitions

def processMultiThreaded(partitions: list[pd.DataFrame]):
    # Student task 1.3
    # process partitions in parallel using the single-threaded function
    from multiprocessing.pool import ThreadPool
    if not partitions:
        return pd.DataFrame(
            columns=["A.MMSI", "A.DateTime", "B.MMSI", "B.DateTime"]
        )
    numWorkers = min(len(partitions), mp.cpu_count())
    with ThreadPool(processes=numWorkers) as pool:
        results = pool.map(processSingleThreaded, partitions)
    # merge results and remove duplicates caused by overlapping partitions
    collisions = pd.concat(results, ignore_index=True)
    collisions = collisions.drop_duplicates().reset_index(drop=True)

    return collisions

def main():
    data = getData()

    collisions1 = processSingleThreaded(data)

    partitions = partitionData(data, None)
    collisions2 = processMultiThreaded(partitions)

    collisions1 = collisions1.sort_values(["A.MMSI", "A.DateTime", "B.MMSI", "B.DateTime"]).reset_index(drop=True)
    collisions2 = collisions2.sort_values(["A.MMSI", "A.DateTime", "B.MMSI", "B.DateTime"]).reset_index(drop=True)
    collisionsDiff = collisions1.compare(collisions2)
    if(collisionsDiff.empty):
        print("Single-threaded results and multi-threaded results are equivalent.")
    else:
        print(f'ERROR: Multi-threaded results differ from single-threaded results.\n Difference:\n{collisionsDiff}')
        exit(-1)

    collisions1.to_pickle("collisions_pandas.pkl")

if __name__ == "__main__":
    main()
