"""
Centralized database connection logic for Couchbase.
"""

import os
import logging
from datetime import timedelta
from typing import Optional

from couchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions

logger = logging.getLogger(__name__)

# Singleton instance
_CLUSTER: Optional[Cluster] = None

def get_cluster_connection() -> Optional[Cluster]:
    """
    Get a Couchbase cluster connection.
    Returns the existing connection if one exists, otherwise creates a new one.
    """
    global _CLUSTER
    
    if _CLUSTER:
        return _CLUSTER

    try:
        conn_string = os.getenv("CB_CONN_STRING", "couchbase://localhost")
        username = os.getenv("CB_USERNAME", "Administrator")
        password = os.getenv("CB_PASSWORD", "password")
        
        logger.info(f"Connecting to Couchbase at {conn_string}...")
        
        auth = PasswordAuthenticator(username, password)
        options = ClusterOptions(authenticator=auth)
        options.apply_profile("wan_development")

        cluster = Cluster(conn_string, options)
        cluster.wait_until_ready(timedelta(seconds=20))
        
        _CLUSTER = cluster
        logger.info(" Successfully connected to Couchbase")
        return _CLUSTER
        
    except Exception as e:
        logger.error(f" Failed to connect to Couchbase: {e}")
        return None

def get_collection(cluster=None, bucket_name=None, scope_name=None, collection_name=None):
    """
    Get a specific collection from the cluster.
    """
    if not cluster:
        cluster = get_cluster_connection()
        if not cluster:
            raise ConnectionError("Could not obtain cluster connection")

    bucket_name = bucket_name or os.getenv("CB_BUCKET", "travel-sample")
    scope_name = scope_name or os.getenv("CB_SCOPE", "agentc_data")
    collection_name = collection_name or os.getenv("CB_COLLECTION", "candidates")

    bucket = cluster.bucket(bucket_name)
    scope = bucket.scope(scope_name)
    return scope.collection(collection_name)


