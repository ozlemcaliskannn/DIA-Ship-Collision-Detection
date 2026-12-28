
"""
Data Integration and Large-scale Analysis Exercise 2026/2027
Technische Universitaet Berlin

@author{ywcb00}

Adapted from Robertas Jurkus et al.
https://github.com/RobJur/rnn-vessels-trajectory-prediction
https://doi.org/10.1016/j.engappai.2023.106448
"""

import glob
import numpy as np
from pyproj import Geod
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import col, desc, lag, least, udf
import pyspark.sql.types as pstypes
import pyspark.pandas as pspd

spark = SparkSession.builder.master("local[*]").config("spark.driver.memory", "4g").getOrCreate()

RESAMPLE_FREQUENCY = '60s'
DISTANCE_THRESHOLD = 100 # meters
LOOKAHEAD_TIME = 5 * 60 # seconds

def loadData() -> pspd.DataFrame:
    # === Data Loading ===
    # Path to the data (folders)
    path = ['data']
    print(f'=== Reading AIS data from the following paths: {",".join(path)} ===')
    frames = []
    for p in path:
        # Get data file names
        allFiles = glob.glob(p + "/*.csv")
        for filename in allFiles:
            dfFile = pspd.read_csv(filename, header=0, sep=',', index_col=None)
            frames.append(dfFile)
    # Concatenate all data into one DataFrame
    data = pspd.concat(frames)
    return data

def preprocess(data: pspd.DataFrame) -> pspd.DataFrame:
    # Student task 2.1
    import pandas as pd
    from pyspark.sql.functions import lit, monotonically_increasing_id

    def resampleVessel(reports: pd.DataFrame) -> pd.DataFrame:
        # same resampling as in the pandas implementation, applied to a single vessel
        reports = reports.sort_values("ReportOrder").drop(columns="ReportOrder")
        reports["DateTime"] = pd.to_datetime(reports["# Timestamp"])
        reports = (reports.drop_duplicates(subset=["DateTime"])
            .set_index("DateTime").resample(RESAMPLE_FREQUENCY).nearest(limit=1)
            .dropna(how="all").drop_duplicates().reset_index(drop=True))
        # retain original timestamp as datetime type
        reports["DateTime"] = pd.to_datetime(reports["# Timestamp"])
        return reports

    print('=== Transforming the data (i.e., feature selection, resampling, etc.) ===')
    # select interested features
    reports = data[["MMSI", "# Timestamp", "Longitude", "Latitude", "SOG", "Heading"]].to_spark()
    # remember the file order, since shuffling would make the choice among
    # multiple reports with the same timestamp non-deterministic
    reports = reports.dropna().withColumn("ReportOrder", monotonically_increasing_id())

    # resample the vessels in parallel, with an explicit number of partitions since Spark
    # would otherwise merge small partitions and process the vessels sequentially
    numPartitions = 2 * spark.sparkContext.defaultParallelism
    reports = reports.repartition(numPartitions, "MMSI")
    schema = ("MMSI long, `# Timestamp` string, Longitude double, Latitude double, "
        "SOG double, Heading double, DateTime timestamp")
    reports = reports.groupBy("MMSI").applyInPandas(resampleVessel, schema)

    # look ahead until the next report of the vessel, but at most LOOKAHEAD_TIME seconds
    # (least() ignores the null value of the last report)
    nextReport = lag("DateTime").over(Window.partitionBy("MMSI").orderBy(desc("DateTime")))
    reportDiffTime = nextReport.cast("long") - col("DateTime").cast("long")
    reports = reports.withColumn("LookaheadTime", least(lit(LOOKAHEAD_TIME), reportDiffTime))

    # the default index type would trigger an additional job to enumerate all rows
    with pspd.option_context("compute.default_index_type", "distributed"):
        return reports.pandas_api()

def getData() -> pspd.DataFrame:
    data = loadData()
    data = preprocess(data)
    return data

geod = Geod(ellps='WGS84', proj="utm", zone=33)
def getFuturePosition(lon, lat, azi, dist):
    futLon, futLat, bckAzi = geod.fwd(lon, lat, azi, dist)
    return futLon, futLat

def distanceBetweenCoordinates(thisPos, thatPos):
    azi12, azi21, dist = geod.inv(thisPos[0], thisPos[1], thatPos[0], thatPos[1])
    return dist

# convert knots to meters per second
def ktsToMps(velocityKnots):
    return velocityKnots * 1_852 / (60 * 60)
ktsToMps_udf = udf(ktsToMps, pstypes.DoubleType())

def partitionData(data: pspd.DataFrame):
    # Student task 2.2
    # Assign each report to all cells of a time x latitude grid that the vessel can reach
    # during its lookahead time. Colliding vessels share at least one cell, which allows for
    # an equi-join on (TimeBucket, LatBand) instead of comparing all pairs of reports.
    # A pair may share multiple cells and must only be considered in the cell where
    #     TimeBucket == greatest(A.FirstTimeBucket, B.FirstTimeBucket) and
    #     LatBand == greatest(A.FirstLatBand, B.FirstLatBand)
    # to obtain each collision exactly once without removing duplicates afterwards.
    # Pairs with disjoint ranges [MinLatitude, MaxLatitude] cannot collide.
    from pyspark.sql.functions import cos, explode, floor, greatest, lit, radians, sequence

    timeBucketSize = LOOKAHEAD_TIME # seconds, i.e., at most two buckets per report
    latBandSize = 0.05 # degrees (approx. 5.5 km)
    metersPerDegree = 110_000 # lower bound for one degree of latitude

    startTime = col("DateTime").cast("long")
    # latitude range covered during the lookahead time, where both vessels
    # of a pair contribute one half of the distance threshold
    latChange = (ktsToMps(col("SOG")) * cos(radians(col("Heading")))
        * col("LookaheadTime") / metersPerDegree)
    latMargin = DISTANCE_THRESHOLD / 2 / metersPerDegree
    minLat = col("Latitude") + least(latChange, lit(0.0)) - latMargin
    maxLat = col("Latitude") + greatest(latChange, lit(0.0)) + latMargin

    reports = (data.to_spark()
        .withColumn("FirstTimeBucket", floor(startTime / timeBucketSize))
        .withColumn("MinLatitude", minLat)
        .withColumn("MaxLatitude", maxLat)
        .withColumn("FirstLatBand", floor(col("MinLatitude") / latBandSize))
        .withColumn("TimeBucket", explode(sequence(col("FirstTimeBucket"),
            floor((startTime + col("LookaheadTime")) / timeBucketSize))))
        .withColumn("LatBand", explode(sequence(col("FirstLatBand"),
            floor(col("MaxLatitude") / latBandSize)))))

    # explicit number of partitions, since Spark would otherwise merge small partitions
    # and thereby reduce the parallelism of the expensive collision checks
    numPartitions = 2 * spark.sparkContext.defaultParallelism
    reports = reports.repartition(numPartitions, "TimeBucket", "LatBand")

    with pspd.option_context("compute.default_index_type", "distributed"):
        return reports.pandas_api()

def process(partitions) -> pspd.DataFrame:
    # Student task 2.3
    from pyspark.sql.functions import greatest

    def getPositionAndVelocity(pairs, vessel):
        lon, lat, heading, sog = (pairs[f"{vessel}_{feature}"].to_numpy()
            for feature in ("Longitude", "Latitude", "Heading", "SOG"))
        position = np.array([lon, lat])
        # change in position (in degrees) after one second
        velocity = np.array(getFuturePosition(lon, lat, heading, ktsToMps(sog))) - position
        return position, velocity

    def filterCollisions(batches):
        # same check as checkCollision() in the pandas implementation, but vectorized,
        # i.e., applied to all pairs of a batch at once
        for pairs in batches:
            posA, velA = getPositionAndVelocity(pairs, "A")
            posB, velB = getPositionAndVelocity(pairs, "B")
            startA, startB = pairs["A_StartTime"].to_numpy(), pairs["B_StartTime"].to_numpy()
            # time range (in seconds) in which both reports are valid
            startTime = np.maximum(startA, startB)
            duration = np.minimum(pairs["A_EndTime"], pairs["B_EndTime"]).to_numpy() - startTime
            # positions at the start of the time range
            posA = posA + velA * (startTime - startA)
            posB = posB + velB * (startTime - startB)
            # time of the minimum distance (in seconds from the start of the time range)
            posDiff, velDiff = posA - posB, velA - velB
            with np.errstate(divide="ignore", invalid="ignore"):
                minTime = -np.sum(posDiff * velDiff, axis=0) / np.sum(velDiff ** 2, axis=0)
            # the distance does not change if both vessels have the same velocity (NaN)
            minTime = np.clip(np.nan_to_num(minTime, nan=0.0), 0, duration)
            minDist = distanceBetweenCoordinates(posA + minTime * velA, posB + minTime * velB)
            yield pairs.loc[minDist < DISTANCE_THRESHOLD,
                ["A_MMSI", "A_DateTime", "B_MMSI", "B_DateTime"]]

    reports = (partitions.to_spark().drop("# Timestamp")
        .withColumn("StartTime", col("DateTime").cast("long"))
        .withColumn("EndTime", col("StartTime") + col("LookaheadTime")))
    reportsA = reports.select([col(c).alias(f"A_{c}") for c in reports.columns])
    reportsB = reports.select([col(c).alias(f"B_{c}") for c in reports.columns])

    pairs = reportsA.join(reportsB,
        # equi-join on the cells of the grid, considering each pair of vessels only once
        (col("A_TimeBucket") == col("B_TimeBucket")) & (col("A_LatBand") == col("B_LatBand"))
        & (col("A_MMSI") < col("B_MMSI"))
        # only consider the first shared cell to avoid duplicates (see partitionData)
        & (col("A_TimeBucket") == greatest("A_FirstTimeBucket", "B_FirstTimeBucket"))
        & (col("A_LatBand") == greatest("A_FirstLatBand", "B_FirstLatBand"))
        # the time ranges and latitude ranges of both reports must overlap
        & (col("A_StartTime") <= col("B_EndTime")) & (col("B_StartTime") <= col("A_EndTime"))
        & (col("A_MinLatitude") <= col("B_MaxLatitude"))
        & (col("B_MinLatitude") <= col("A_MaxLatitude"))
        # not moving vessels are not in a collision situation
        & ((col("A_SOG") != 0) | (col("B_SOG") != 0)))

    collisions = pairs.mapInPandas(filterCollisions,
        "A_MMSI long, A_DateTime timestamp, B_MMSI long, B_DateTime timestamp")
    collisions = collisions.toDF("A.MMSI", "A.DateTime", "B.MMSI", "B.DateTime")

    # main() calls toPandas(), but pyspark.pandas only provides this method as to_pandas()
    pspd.DataFrame.toPandas = pspd.DataFrame.to_pandas
    with pspd.option_context("compute.default_index_type", "distributed"):
        return collisions.pandas_api()

def main():
    data = getData()
    partitions = partitionData(data)
    collisions = process(partitions)

    collisions = collisions.toPandas()
    collisions = collisions.sort_values(["A.MMSI", "A.DateTime", "B.MMSI", "B.DateTime"]).reset_index(drop=True)
    collisions.to_pickle("collisions_spark.pkl")
    try:
        import pandas as pd
        collisionsPandas = pd.read_pickle("collisions_pandas.pkl")
        if(collisions.shape[0] != collisionsPandas.shape[0]):
            print(f'ERROR: Different numbers of collisions: {collisionsPandas.shape[0]} (Pandas) vs. {collisions.shape[0]} (Spark).')
            exit(-2)
        else:
            collisionsDiff = collisions.compare(collisionsPandas)
            if(collisionsDiff.empty):
                print("Spark results and Pandas results are equivalent.")
            else:
                print(f'ERROR: Spark results differ from Pandas results.\n Difference:\n{collisionsDiff}')
                exit(-1)
    except FileNotFoundError:
        print("Could not find Pandas results to compare against.")
        exit(1)

if __name__ == "__main__":
    main()
