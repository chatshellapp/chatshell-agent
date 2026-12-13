use serde::{Deserialize, Serialize};

use super::attachment::UserAttachment;
use super::context::ContextEnrichment;
use super::process_step::ProcessStep;

/// All resources associated with a message
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct MessageResources {
    pub attachments: Vec<UserAttachment>,
    pub contexts: Vec<ContextEnrichment>,
    pub steps: Vec<ProcessStep>,
}
