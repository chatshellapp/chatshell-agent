//! `ask_user` inside a session's turns.
//!
//! Core runs the tool (schema, validation, result text); the host only
//! shows the questions. A turn that offers the tool reports each request as
//! [`AskUserEvent::Requested`] and waits until the host answers through
//! [`AskUserBroker::answer`] (the session's `answer_ask_user`). Every
//! request ends with [`AskUserEvent::Closed`], answered or not, so the host
//! can drop a sheet whose turn was stopped.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use tokio::sync::oneshot;

use crate::tools::ask_user::{AskUserOutcome, AskUserPrompter, AskUserRequest, AskUserTool};

/// What a turn reports about its `ask_user` requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AskUserEvent {
    /// Show `request`; answer it with `request_id`.
    Requested {
        request_id: String,
        request: AskUserRequest,
    },
    /// The request is over (answered, or the turn stopped waiting).
    Closed { request_id: String },
}

pub type AskUserEmitter = Arc<dyn Fn(AskUserEvent) + Send + Sync>;

/// The session's open `ask_user` requests, by id.
#[derive(Default)]
pub struct AskUserBroker {
    pending: Mutex<HashMap<String, oneshot::Sender<AskUserOutcome>>>,
}

impl AskUserBroker {
    /// Deliver the user's answer. `false` when the request is unknown or
    /// already closed.
    pub fn answer(&self, request_id: &str, outcome: AskUserOutcome) -> bool {
        let sender = self
            .pending
            .lock()
            .ok()
            .and_then(|mut pending| pending.remove(request_id));
        sender.is_some_and(|sender| sender.send(outcome).is_ok())
    }

    /// The `ask_user` tool for one turn, reporting through `emit`.
    pub(crate) fn tool(self: &Arc<Self>, emit: AskUserEmitter) -> AskUserTool {
        AskUserTool::new(Arc::new(TurnPrompter {
            broker: self.clone(),
            emit,
        }))
    }

    fn close(&self, request_id: &str) {
        if let Ok(mut pending) = self.pending.lock() {
            pending.remove(request_id);
        }
    }
}

struct TurnPrompter {
    broker: Arc<AskUserBroker>,
    emit: AskUserEmitter,
}

/// Closes the request however its wait ends (answered, or the turn
/// dropped the tool call).
struct CloseOnDrop {
    broker: Arc<AskUserBroker>,
    emit: AskUserEmitter,
    request_id: String,
}

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        self.broker.close(&self.request_id);
        (self.emit)(AskUserEvent::Closed {
            request_id: self.request_id.clone(),
        });
    }
}

impl AskUserPrompter for TurnPrompter {
    fn prompt(&self, request: AskUserRequest) -> BoxFuture<'static, AskUserOutcome> {
        let request_id = uuid::Uuid::now_v7().to_string();
        let (sender, receiver) = oneshot::channel();
        if let Ok(mut pending) = self.broker.pending.lock() {
            pending.insert(request_id.clone(), sender);
        }
        let guard = CloseOnDrop {
            broker: self.broker.clone(),
            emit: self.emit.clone(),
            request_id: request_id.clone(),
        };
        (self.emit)(AskUserEvent::Requested {
            request_id,
            request,
        });
        Box::pin(async move {
            let _guard = guard;
            receiver.await.unwrap_or(AskUserOutcome::Cancelled)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ask_user::{AskUserAnswer, parse_request};

    fn request() -> AskUserRequest {
        parse_request(&serde_json::json!({
            "questions": [{ "id": "color", "question": "Which color?",
                "options": [{ "label": "Red" }, { "label": "Blue" }] }]
        }))
        .unwrap()
    }

    fn recording() -> (AskUserEmitter, Arc<Mutex<Vec<AskUserEvent>>>) {
        let events: Arc<Mutex<Vec<AskUserEvent>>> = Arc::default();
        let sink = events.clone();
        (
            Arc::new(move |event| sink.lock().unwrap().push(event)),
            events,
        )
    }

    fn requested_id(events: &Mutex<Vec<AskUserEvent>>) -> String {
        match events.lock().unwrap().first() {
            Some(AskUserEvent::Requested { request_id, .. }) => request_id.clone(),
            other => panic!("expected a request, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn an_answer_reaches_the_waiting_call_and_closes_the_request() {
        let broker = Arc::new(AskUserBroker::default());
        let (emit, events) = recording();
        let prompter = TurnPrompter {
            broker: broker.clone(),
            emit,
        };
        let waiting = prompter.prompt(request());
        let id = requested_id(&events);
        let answers = vec![AskUserAnswer {
            question_id: "color".into(),
            selected: vec!["o2".into()],
            text: None,
        }];
        assert!(broker.answer(&id, AskUserOutcome::Answered(answers.clone())));
        assert_eq!(waiting.await, AskUserOutcome::Answered(answers));
        assert!(
            !broker.answer(&id, AskUserOutcome::Declined),
            "answered once"
        );
        assert_eq!(
            events.lock().unwrap().last(),
            Some(&AskUserEvent::Closed { request_id: id })
        );
    }

    #[tokio::test]
    async fn a_dropped_call_closes_its_request() {
        let broker = Arc::new(AskUserBroker::default());
        let (emit, events) = recording();
        let prompter = TurnPrompter {
            broker: broker.clone(),
            emit,
        };
        let waiting = prompter.prompt(request());
        let id = requested_id(&events);
        drop(waiting);
        assert_eq!(
            events.lock().unwrap().last(),
            Some(&AskUserEvent::Closed {
                request_id: id.clone()
            })
        );
        assert!(!broker.answer(&id, AskUserOutcome::Declined));
    }

    #[test]
    fn an_unknown_request_is_not_answered() {
        let broker = AskUserBroker::default();
        assert!(!broker.answer("nope", AskUserOutcome::Declined));
    }
}
