//! The phones' `read` tool: core's `ReadTool` over the conversation's
//! attachments (`attachment://` references only), with image questions
//! answered by the auxiliary vision model and video frames decoded by the
//! app's media APIs. Pass it to `ChatShellSession::start_turn`.

use std::path::{Path, PathBuf};

use super::*;
use chatshell_agent_core as core;
use futures::future::BoxFuture;

/// The auxiliary model that answers questions about images.
#[derive(Debug, Clone, uniffi::Record)]
pub struct VisionModel {
    pub provider: ProviderConfig,
    pub model: String,
}

/// A video's metadata, as the app's media API reports it.
#[derive(Debug, Clone, Default, uniffi::Record)]
pub struct VideoMetadata {
    pub duration_secs: Option<f64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub fps: Option<f64>,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
    pub container: Option<String>,
}

/// Decodes videos with the app's media API (AVFoundation,
/// `MediaMetadataRetriever`). Each call must answer through its
/// completion exactly once, from any thread.
#[uniffi::export(with_foreign)]
pub trait VideoFrameSource: Send + Sync {
    /// The metadata of the video at `path`.
    fn probe(&self, path: String, completion: Arc<VideoProbeCompletion>);
    /// One frame at `seconds` as PNG or JPEG bytes, `max_width` pixels wide
    /// when set (full size otherwise).
    fn frame(
        &self,
        path: String,
        seconds: f64,
        max_width: Option<u32>,
        completion: Arc<VideoFrameCompletion>,
    );
}

/// Supplies attachments of the conversation that are not files in the
/// attachments directory (iOS keeps synced files in its blob store). Must
/// answer through `completion` exactly once, from any thread.
#[uniffi::export(with_foreign)]
pub trait AttachmentFiles: Send + Sync {
    /// A local file holding `reference` (`attachment://…`), or a failure
    /// the model reads (still syncing, not on this device).
    fn file(&self, reference: String, completion: Arc<AttachmentFileCompletion>);
}

/// The reply channel for one `AttachmentFiles::file` call.
#[derive(uniffi::Object)]
pub struct AttachmentFileCompletion {
    sender: Reply<PathBuf>,
}

#[uniffi::export]
impl AttachmentFileCompletion {
    /// The local file's path. `false` when already answered.
    pub fn succeed(&self, path: String) -> bool {
        self.sender.send(Ok(PathBuf::from(path)))
    }

    /// No file is available; `message` tells the model why. `false` when
    /// already answered.
    pub fn fail(&self, message: String) -> bool {
        self.sender.send(Err(message))
    }
}

struct ForeignFiles(Arc<dyn AttachmentFiles>);

impl core::tools::ReferenceResolver for ForeignFiles {
    fn resolve(&self, reference: &str) -> BoxFuture<'static, Result<PathBuf, String>> {
        let (sender, rx) = Reply::new();
        self.0.file(
            reference.to_string(),
            Arc::new(AttachmentFileCompletion { sender }),
        );
        Box::pin(answer(rx))
    }
}

/// The reply channel for one `VideoFrameSource::probe` call.
#[derive(uniffi::Object)]
pub struct VideoProbeCompletion {
    sender: Reply<core::video::VideoInfo>,
}

#[uniffi::export]
impl VideoProbeCompletion {
    /// `false` when already answered.
    pub fn succeed(&self, metadata: VideoMetadata) -> bool {
        self.sender.send(Ok(core::video::VideoInfo {
            duration_secs: metadata.duration_secs,
            width: metadata.width,
            height: metadata.height,
            fps: metadata.fps,
            video_codec: metadata.video_codec,
            audio_codec: metadata.audio_codec,
            container: metadata.container,
        }))
    }

    /// The video could not be read. `false` when already answered.
    pub fn fail(&self, message: String) -> bool {
        self.sender.send(Err(message))
    }
}

/// The reply channel for one `VideoFrameSource::frame` call.
#[derive(uniffi::Object)]
pub struct VideoFrameCompletion {
    sender: Reply<Vec<u8>>,
}

#[uniffi::export]
impl VideoFrameCompletion {
    /// The encoded frame. `false` when already answered.
    pub fn succeed(&self, image: Vec<u8>) -> bool {
        self.sender.send(Ok(image))
    }

    /// No frame could be decoded. `false` when already answered.
    pub fn fail(&self, message: String) -> bool {
        self.sender.send(Err(message))
    }
}

/// A one-shot answer from the app.
struct Reply<T>(parking_lot::Mutex<Option<tokio::sync::oneshot::Sender<Result<T, String>>>>);

impl<T> Reply<T> {
    fn new() -> (Self, tokio::sync::oneshot::Receiver<Result<T, String>>) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        (Self(parking_lot::Mutex::new(Some(tx))), rx)
    }

    fn send(&self, value: Result<T, String>) -> bool {
        self.0
            .lock()
            .take()
            .is_some_and(|sender| sender.send(value).is_ok())
    }
}

async fn answer<T>(rx: tokio::sync::oneshot::Receiver<Result<T, String>>) -> Result<T, String> {
    rx.await
        .unwrap_or_else(|_| Err("the app closed the video without an answer".into()))
}

struct ForeignVideo(Arc<dyn VideoFrameSource>);

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

impl core::video::VideoDecoder for ForeignVideo {
    fn probe(&self, video: &Path) -> BoxFuture<'static, Result<core::video::VideoInfo, String>> {
        let (sender, rx) = Reply::new();
        self.0
            .probe(path_text(video), Arc::new(VideoProbeCompletion { sender }));
        Box::pin(answer(rx))
    }

    fn frame(
        &self,
        video: &Path,
        seconds: f64,
        width: Option<u32>,
    ) -> BoxFuture<'static, Result<Vec<u8>, String>> {
        let (sender, rx) = Reply::new();
        self.0.frame(
            path_text(video),
            seconds,
            width,
            Arc::new(VideoFrameCompletion { sender }),
        );
        Box::pin(answer(rx))
    }
}

/// Image questions through the auxiliary vision model.
struct Vision(core::ProviderConfig, String);

impl core::tools::ImageQuestionResponder for Vision {
    fn answer(
        &self,
        image: core::tools::ImageInput,
        question: String,
    ) -> BoxFuture<'static, Result<String, String>> {
        let (provider, model) = (self.0.clone(), self.1.clone());
        Box::pin(async move {
            core::tools::image_question::ask_vision_model(&provider, &model, image, &question).await
        })
    }
}

/// One turn's `read` tool over one conversation's attachments.
#[derive(uniffi::Object)]
pub struct AttachmentReader {
    tool: core::tools::ReadTool,
}

#[uniffi::export]
impl AttachmentReader {
    /// `attachments_dir`: the app's attachments directory (rows written on
    /// another device are found there by name). `main_model_sees_images`:
    /// false for a text-only model, which then gets metadata and is pointed
    /// at `question`. `vision` answers `question`; `video` decodes videos
    /// (none: videos cannot be read). `files` supplies attachments that are
    /// not in `attachments_dir`.
    #[uniffi::constructor]
    pub fn new(
        store: Arc<ChatShellStore>,
        conversation_id: String,
        attachments_dir: String,
        main_model_sees_images: bool,
        vision: Option<VisionModel>,
        video: Option<Arc<dyn VideoFrameSource>>,
        files: Option<Arc<dyn AttachmentFiles>>,
    ) -> Arc<Self> {
        let mut references = core::tools::conversation_references::ConversationReferences::new(
            store.db(),
            conversation_id,
            PathBuf::from(attachments_dir),
        );
        if let Some(files) = files {
            references = references.with_missing_files(Arc::new(ForeignFiles(files)));
        }
        let mut tool = core::tools::ReadTool::new()
            .with_reference_resolver(Arc::new(references))
            .with_main_model_vision(main_model_sees_images)
            .with_video_decoder(match video {
                Some(source) => Arc::new(ForeignVideo(source)),
                None => Arc::new(NoVideo),
            })
            .references_only();
        if let Some(vision) = vision {
            tool = tool.with_image_question(Arc::new(Vision(vision.provider.into(), vision.model)));
        }
        Arc::new(Self { tool })
    }
}

impl AttachmentReader {
    pub(crate) fn tool(&self) -> core::tools::ReadTool {
        self.tool.clone()
    }
}

/// A host without a video decoder: never falls back to a desktop ffmpeg.
struct NoVideo;

impl core::video::VideoDecoder for NoVideo {
    fn probe(&self, _video: &Path) -> BoxFuture<'static, Result<core::video::VideoInfo, String>> {
        Box::pin(async { Err("videos cannot be read on this device".to_string()) })
    }

    fn frame(
        &self,
        _video: &Path,
        _seconds: f64,
        _width: Option<u32>,
    ) -> BoxFuture<'static, Result<Vec<u8>, String>> {
        Box::pin(async { Err("videos cannot be read on this device".to_string()) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Answers like an app's media API, from another thread.
    struct ThreadedFrames;

    impl VideoFrameSource for ThreadedFrames {
        fn probe(&self, _path: String, completion: Arc<VideoProbeCompletion>) {
            std::thread::spawn(move || {
                completion.succeed(VideoMetadata {
                    duration_secs: Some(6.0),
                    width: Some(32),
                    height: Some(24),
                    ..Default::default()
                });
            });
        }

        fn frame(
            &self,
            _path: String,
            _seconds: f64,
            max_width: Option<u32>,
            completion: Arc<VideoFrameCompletion>,
        ) {
            std::thread::spawn(move || {
                let width = max_width.unwrap_or(32);
                let mut png = Vec::new();
                image::DynamicImage::new_rgb8(width, width * 3 / 4)
                    .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
                    .unwrap();
                completion.succeed(png);
                // A second answer is ignored.
                assert!(!completion.fail("late".into()));
            });
        }
    }

    async fn read(reader: &AttachmentReader, path: &str) -> String {
        use rig::tool::Tool as _;
        let args: core::tools::ReadArgs =
            serde_json::from_value(serde_json::json!({ "path": path })).unwrap();
        let mut ctx = rig::tool::ToolContext::default();
        match reader.tool().call(&mut ctx, args).await {
            Ok(out) => out,
            Err(e) => e.to_string(),
        }
    }

    #[tokio::test]
    async fn reads_this_conversations_attachments_only() {
        let dir = tempfile::tempdir().unwrap();
        let attachments = dir.path().join("attachments");
        std::fs::create_dir_all(&attachments).unwrap();
        std::fs::write(attachments.join("abc.txt"), "hello from a phone\n").unwrap();
        std::fs::write(attachments.join("clip.mp4"), "video bytes").unwrap();
        let store =
            open_chat_shell_store(dir.path().join("app.db").to_string_lossy().into()).unwrap();
        let conversation = store.create_conversation(None, "t".into()).unwrap().id;
        let message = store
            .db()
            .create_message(core::store::models::CreateMessageRequest {
                conversation_id: Some(conversation.clone()),
                parent_id: None,
                sender_type: "user".into(),
                sender_id: None,
                content: "see attached".into(),
                tokens: None,
            })
            .await
            .unwrap();
        for name in ["abc.txt", "clip.mp4"] {
            let file = store
                .db()
                .create_file_attachment(core::store::models::CreateFileAttachmentRequest {
                    file_name: name.into(),
                    file_size: 5,
                    mime_type: "application/octet-stream".into(),
                    // Written on another phone: an absolute path there.
                    storage_path: format!("/data/user/0/app/files/attachments/{name}"),
                    content_hash: name.into(),
                })
                .await
                .unwrap();
            store
                .db()
                .link_message_attachment(&message.id, &file.id, None)
                .await
                .unwrap();
        }
        let reader = AttachmentReader::new(
            store,
            conversation,
            attachments.to_string_lossy().into(),
            true,
            None,
            Some(Arc::new(ThreadedFrames)),
            None,
        );

        assert!(
            read(&reader, "attachment://abc.txt")
                .await
                .contains("hello from a phone")
        );
        let video = read(&reader, "attachment://clip.mp4").await;
        assert!(video.starts_with("[Video: 0:06, 32x24"), "{video}");
        assert!(video.contains("data:image/png;base64,"), "{video}");
        let refused = read(&reader, &attachments.join("abc.txt").to_string_lossy()).await;
        assert!(refused.contains("Only files attached"), "{refused}");
    }
}
