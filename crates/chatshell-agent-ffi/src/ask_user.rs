//! `ask_user` records. Core runs the tool inside a turn (`TurnRequest`
//! `ask_user`); the app shows `TurnEvent::AskUserRequested`, answers through
//! `ChatShellSession::answer_ask_user`, and drops the sheet on
//! `TurnEvent::AskUserClosed`. Schema, validation and result text are the
//! core's, identical to desktop.

use chatshell_agent_core::tools::ask_user as engine;

/// One option. `id` is runtime-assigned (`o1`, `o2`, ...).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct AskUserOption {
    pub id: String,
    pub label: String,
    pub description: Option<String>,
    pub recommended: bool,
}

/// One question. No options means a free-text question.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct AskUserQuestion {
    pub id: String,
    pub question: String,
    pub header: Option<String>,
    pub multi: bool,
    pub options: Vec<AskUserOption>,
}

/// A validated `ask_user` call, ready to show.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct AskUserRequest {
    pub questions: Vec<AskUserQuestion>,
}

/// What the user entered for one question: selected option ids, and typed
/// text (the answer when nothing is selected, otherwise a note).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct AskUserAnswer {
    pub question_id: String,
    pub selected: Vec<String>,
    pub text: Option<String>,
}

/// How a request ended.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum AskUserOutcome {
    /// Submitted; questions without an entry count as skipped.
    Answered { answers: Vec<AskUserAnswer> },
    /// The user wants to discuss in chat; answers given so far are kept.
    Discuss { answers: Vec<AskUserAnswer> },
    /// Dismissed without answering.
    Declined,
    /// Closed without the user (the turn was stopped).
    Cancelled,
}

impl From<engine::AskUserRequest> for AskUserRequest {
    fn from(value: engine::AskUserRequest) -> Self {
        Self {
            questions: value
                .questions
                .into_iter()
                .map(|q| AskUserQuestion {
                    id: q.id,
                    question: q.question,
                    header: q.header,
                    multi: q.multi,
                    options: q
                        .options
                        .into_iter()
                        .map(|o| AskUserOption {
                            id: o.id,
                            label: o.label,
                            description: o.description,
                            recommended: o.recommended,
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

impl From<AskUserRequest> for engine::AskUserRequest {
    fn from(value: AskUserRequest) -> Self {
        Self {
            questions: value
                .questions
                .into_iter()
                .map(|q| engine::AskUserQuestion {
                    id: q.id,
                    question: q.question,
                    header: q.header,
                    multi: q.multi,
                    options: q
                        .options
                        .into_iter()
                        .map(|o| engine::AskUserOption {
                            id: o.id,
                            label: o.label,
                            description: o.description,
                            recommended: o.recommended,
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

fn answers(answers: Vec<AskUserAnswer>) -> Vec<engine::AskUserAnswer> {
    answers
        .into_iter()
        .map(|a| engine::AskUserAnswer {
            question_id: a.question_id,
            selected: a.selected,
            text: a.text,
        })
        .collect()
}

impl From<AskUserOutcome> for engine::AskUserOutcome {
    fn from(value: AskUserOutcome) -> Self {
        match value {
            AskUserOutcome::Answered { answers: a } => Self::Answered(answers(a)),
            AskUserOutcome::Discuss { answers: a } => Self::Discuss(answers(a)),
            AskUserOutcome::Declined => Self::Declined,
            AskUserOutcome::Cancelled => Self::Cancelled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip_through_the_core() {
        let request = engine::parse_request(&serde_json::json!({
            "questions": [{ "id": "db", "question": "Which?", "options": [
                { "label": "SQLite" }, { "label": "PostgreSQL", "recommended": true }] }]
        }))
        .unwrap();
        let shown: AskUserRequest = request.clone().into();
        assert_eq!(shown.questions[0].options[0].label, "PostgreSQL");
        assert_eq!(shown.questions[0].options[0].id, "o1");
        assert_eq!(engine::AskUserRequest::from(shown), request);

        let outcome: engine::AskUserOutcome = AskUserOutcome::Discuss {
            answers: vec![AskUserAnswer {
                question_id: "db".into(),
                selected: vec!["o2".into()],
                text: Some("for now".into()),
            }],
        }
        .into();
        let text = engine::format_outcome(&request, &outcome);
        assert!(text.contains("\"selected\":[\"SQLite\"]"), "{text}");
        assert!(text.contains("\"note\":\"for now\""), "{text}");
    }
}
