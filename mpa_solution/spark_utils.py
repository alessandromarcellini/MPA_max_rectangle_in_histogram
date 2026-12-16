"""SparkContext creation (local[k])."""
import os
import sys
from pathlib import Path

from pyspark import SparkConf, SparkContext

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)


def create_spark_context(cores="*", app_name="largest-rectangle-mpc"):
    """Local SparkContext on `cores` cores ("*" = all of them)."""
    # workers: same interpreter as the driver, and able to import mpa_solution
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

    conf = (SparkConf()
        .setMaster(f"local[{cores}]")
        .setAppName(app_name)
        .set("spark.driver.host", "127.0.0.1")
        .set("spark.driver.bindAddress", "127.0.0.1")
        .set("spark.ui.enabled", "false"))

    sc = SparkContext(conf=conf, environment={"PYTHONPATH": PROJECT_ROOT})
    sc.setLogLevel("ERROR")
    return sc