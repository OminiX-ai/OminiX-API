//! ADR 0005 Dynamic Multi-Model Load Scheduling, Elastic Placement, and
//! Per-Node Worker Management (`ominix-node` + `OminiX-API` control plane).

pub mod node_agent;
pub mod policy;
pub mod registry;
pub mod router;
pub mod scheduler;

pub use policy::ClusterConfig;
pub use registry::{
    ClusterPod, ClusterTopologyRegistry, InterNodeLink, NodeLifecycleState, RegisteredNode,
    TopologySnapshot,
};
pub use router::{
    extract_prefix_key_from_chat, extract_prefix_key_from_oasp, extract_prefix_key_from_responses,
};
pub use scheduler::{
    AcquireOptions, AdmissionEventCallback, AdmissionStatus, ClusterError, ClusterScheduler,
    RebalanceRequest, ReplicaLease,
};
