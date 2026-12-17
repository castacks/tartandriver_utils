"""
Object storage helpers for airlab-cloud, over the OpenStack Swift API.

Credentials are read from the standard OS_* env vars, so source an application
credential RC file first (docker/airlab-cloud-appcred.sh, written by
run/setup_airlab_cloud). Needs openstacksdk.
"""
import os
import sys
import time
import hashlib

import openstack
from openstack import exceptions

_CHUNK_SIZE = 1024 * 1024


def connect():
    """
    Authenticate to airlab-cloud with the OS_* env vars

    Returns:
        conn (openstack.connection.Connection): authenticated connection
    """
    if 'OS_AUTH_URL' not in os.environ:
        sys.exit("OS_AUTH_URL is not set. Source an OpenStack RC file "
                 "(docker/airlab-cloud-appcred.sh) before running.")
    return openstack.connect()


def print_progress(current_size: int, total_length: int, start_time: float):
    """Print a one-line progress bar for a running transfer"""
    elapsed = max(time.time() - start_time, 1e-6)
    n_mb = current_size / _CHUNK_SIZE
    rate = n_mb / elapsed
    if total_length:
        frac = current_size / total_length
        bar = '#' * int(frac * 20) + '-' * (20 - int(frac * 20))
        status = '|%s| %.2f/%.2f MB %3d%% [%.2f MB/sec]' % (
            bar, n_mb, total_length / _CHUNK_SIZE, frac * 100, rate)
    else:
        status = '%.2f MB [%.2f MB/sec]' % (n_mb, rate)
    sys.stdout.write('\r' + status)
    sys.stdout.flush()


def download_object(conn, container: str, name: str, dst: str) -> str:
    """
    Download one object from a container to a local file

    Args:
        conn (openstack.connection.Connection): see connect
        container (str): container holding the object e.g. 'models'
        name (str): object name e.g. 'rti_package_7.3.0.tar'
        dst (str): destination file or existing folder
    Returns:
        sha256 (str): hex digest of the downloaded bytes
    """
    if os.path.isdir(dst):
        dst = os.path.join(dst, os.path.basename(name))
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)

    print(f"Downloading {name} from {container}...")
    try:
        meta = conn.object_store.get_object_metadata(name, container=container)
    except exceptions.NotFoundException as e:
        raise FileNotFoundError(
            f"The object '{name}' was not found in container '{container}'.") from e
    total_length = int(meta.content_length or 0)

    # Write to a temp file so an interrupted download is never mistaken for a
    # complete one
    tmp_dst = dst + '.part'
    current_size = 0
    sha256 = hashlib.sha256()
    start_time = time.time()
    with open(tmp_dst, 'wb') as f:
        for chunk in conn.object_store.stream_object(
                name, container=container, chunk_size=_CHUNK_SIZE):
            f.write(chunk)
            sha256.update(chunk)
            current_size += len(chunk)
            print_progress(current_size, total_length, start_time)
    print()

    if total_length and current_size != total_length:
        os.remove(tmp_dst)
        raise IOError(f"Incomplete download: got {current_size} of {total_length} bytes.")

    os.replace(tmp_dst, dst)
    print(f"Successfully downloaded {name} to {dst}!")
    return sha256.hexdigest()


def sha256_file(fp: str) -> str:
    """Hex sha256 of a file"""
    sha256 = hashlib.sha256()
    with open(fp, 'rb') as f:
        for chunk in iter(lambda: f.read(_CHUNK_SIZE), b''):
            sha256.update(chunk)
    return sha256.hexdigest()
