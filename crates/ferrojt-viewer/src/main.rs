//! `ferrojt-viewer` — an interactive JT viewer built on egui and kiss3d.
//!
//! The window follows the reference layout: a *Scene Outliner* column on the
//! left listing the JT logical scene graph, and a 3D viewport filling the rest,
//! with a rotation trihedron in its upper-left corner and a small toolbar across
//! the top.
//!
//! Geometry does **not** go through glTF: [`ferrojt::Model`] accessors are
//! decoded straight into kiss3d [`GpuMesh3d`](kiss3d::resource::GpuMesh3d)
//! buffers ([`meshes`]), and the scene graph becomes a tree of
//! [`SceneNode3d`](kiss3d::scene::SceneNode3d) groups ([`scene`]) so that
//! selecting a row and selecting a shape are the same operation.

mod backdrop;
mod camera;
mod details;
mod export;
mod lod;
mod meshes;
mod picking;
mod resolve;
mod scene;
mod tree;
mod trihedron;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use egui::{
    Align, CursorIcon, Frame, Id, Label, LayerId, Layout, Margin, Order, Pos2, Rect, RichText,
    Sense, Stroke, vec2,
};
use ferrojt::Model;
use ferrojt::jt::JtFile;
use kiss3d::camera::{Camera3d, OrbitCamera3d};
use kiss3d::color::Color;
use kiss3d::event::{Action as EventAction, Key, MouseButton, WindowEvent};
use kiss3d::light::Light;
use kiss3d::prelude::{Vec2, Vec3};
use kiss3d::window::Window;
use rfd::{MessageButtons, MessageDialog, MessageDialogResult, MessageLevel};

use crate::camera::ViewerCamera;
use crate::scene::ViewerScene;

/// What an open action does with the scene that is already on screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenMode {
    /// Close the current scene and start a fresh one with the new files.
    NewScene,
    /// Keep the current scene and add the new files to it.
    AddToScene,
}

/// Height of the toolbar strip, in logical points.
const TOOLBAR: f32 = 34.0;

/// Gap left around the floating toolbar, in logical points.
///
/// The toolbar does not span the window edge to edge: it is a bar with rounded
/// corners set `MARGIN` points in from the top and from both sides, so the
/// viewport gradient shows through on all three sides and the bar reads as
/// floating rather than as a strip welded to the window.
const MARGIN: f32 = 5.0;

/// Smallest the outliner column can be dragged to, in logical points.
const MIN_TREE_WIDTH: f32 = 160.0;

/// Largest share of the window the outliner column may take.
const MAX_TREE_SHARE: f32 = 0.6;

/// Half the width of the strip that grabs the divider, in logical points.
///
/// Six points in total is about as narrow as a pointer target can be and still
/// be hit deliberately; the divider itself is drawn one point wide in the middle
/// of it.
const DIVIDER_GRAB: f32 = 3.0;

/// Smallest the detail pane at the foot of the outliner can be dragged to.
///
/// Below this the pane is a title bar with a single row in it, which is not a
/// pane the user can read anything in.
const MIN_DETAILS_HEIGHT: f32 = 90.0;

/// Largest share of the outliner column the detail pane may take.
///
/// The tree has to stay usable: the split is only worth having while both halves
/// show something, and a detail pane that fills the column leaves no tree to
/// select a row with.
const MAX_DETAILS_SHARE: f32 = 0.6;

/// The project page the toolbar's About button opens.
const PROJECT_URL: &str = "https://github.com/jriegel/FerroJT";

/// Width the About button and its separator are given in the toolbar.
///
/// The status labels truncate rather than pushing the button off the right end,
/// so the bar needs a fixed allowance for it — egui 0.36 has no way to measure
/// a button before laying it out.
const ABOUT_RESERVE: f32 = 78.0;

/// Width the frame-rate readout is given in the toolbar.
///
/// Like the About button it gets a slot of its own: a long file name must not be
/// able to push the number away, and the slot is wide enough for the widest
/// reading (`"1000 fps"`).
const FPS_RESERVE: f32 = 58.0;

/// How long a frame-rate window is, in seconds.
///
/// Half a second is short enough that the number reacts to a change of view
/// within a blink and long enough that a single late frame — decoding a file,
/// resizing the window — does not read as a collapse.
const FPS_WINDOW: f32 = 0.5;

/// How many tree levels a freshly loaded file leaves open.
///
/// `1` shows the roots and their children: enough to orient oneself in the
/// assembly without scrolling through thousands of rows. `SampleJT_Server.jt`
/// has 4489 rows and nests 20 levels deep, so opening all of it shows nothing
/// but a scrollbar.
const TREE_OPEN_LEVEL: usize = 1;

/// Near plane of the fitted frustum, as a fraction of the model radius.
///
/// The clip planes are what makes or breaks a CAD model: JT parts sit flush
/// against each other by design — `SampleJT_Server.jt` has 44 pairs of node
/// boxes closer than 0.02 mm and 79 of its 106 instances thinner than 0.6 mm —
/// and the depth buffer is a `Depth32Float`, whose spacing at distance `z` is
/// about `z² / (near · 2²⁴)`. With the wide frustum this viewer used to start
/// from (`1e-3 .. 1e6` on an 82 mm model) that is 0.12 mm at the centre of the
/// model, coarser than the gaps it has to separate, so coplanar faces trade
/// the depth test pixel by pixel: the diagonal hatching of Z-fighting.
/// `near = r / 1000` brings the spacing down to a few micrometres.
const NEAR: f32 = 1.0e-3;

/// Far plane and largest orbit distance, as a multiple of the model radius.
const FAR: f32 = 1.0e2;

/// Closest orbit distance, as a fraction of the model radius.
///
/// It has to stay beyond [`NEAR`], otherwise zooming in pushes the near plane
/// through the camera and the model disappears instead of growing.
const MIN_DIST: f32 = 2.0e-2;

/// What the toolbar asked for. The buttons cannot act on the window directly:
/// [`Window::draw_ui`] borrows the window while the closure runs.
#[derive(Default)]
struct Commands {
    open: bool,
    fit: bool,
    exit: bool,
    /// The LOD toggle was clicked, so the scene has to be re-measured.
    lod: bool,
    /// The About button was clicked.
    about: bool,
    /// The Export GLB button was clicked.
    export: bool,
}

/// Everything that survives a frame.
/// The part files an assembly refers to, as far as this scene has found them.
///
/// It lives as long as the scene: opening into a new scene starts it afresh,
/// adding to a scene keeps it, so a part already loaded for one assembly is
/// shared by a second assembly that names the same file.
#[derive(Default)]
struct Parts {
    /// Every `.jt` file found below the folders searched so far, by file name.
    index: HashMap<String, PathBuf>,
    /// Folders already searched.
    scanned: HashSet<PathBuf>,
    /// Part files already read, with the root nodes they added to the model.
    loaded: HashMap<PathBuf, Vec<usize>>,
    /// Part files that could not be read; they are not tried a second time.
    failed: HashSet<PathBuf>,
}

/// Safety stop for the number of references followed in one open action.
const MAX_PART_LINKS: usize = 50_000;

struct App {
    /// File opened last.
    path: Option<PathBuf>,
    /// How many files are combined in the scene on screen.
    file_count: usize,
    /// Part files pulled in for the assemblies of the scene.
    parts: Parts,
    /// Neutral model behind the scene, kept for its counts and up axis.
    model: Option<Model>,
    /// Decoded geometry, indexed like `Model::meshes`.
    decoded: Vec<Vec<meshes::Decoded>>,
    /// The kiss3d scene plus the outliner rows derived from it.
    viewer: ViewerScene,
    /// Outliner filter text.
    filter: String,
    /// Outliner row under rename.
    renaming: Option<tree::Rename>,
    /// Up direction of the loaded model, used by the trihedron's view presets.
    up: Vec3,
    /// One-line summary shown in the toolbar.
    status: String,
    /// Level-of-detail summary shown next to the toggle: what is on screen and
    /// what the file would allow.
    lod_status: String,
    /// `true` while the toolbar shows the level-of-detail toggle. A file with a
    /// single tier per part has nothing to switch, so the control is left out.
    show_lod: bool,
    /// Width of the outliner column, in logical points. The user drags the
    /// divider between the column and the viewport to change it.
    tree_width: f32,
    /// Height of the detail pane at the foot of the outliner, in points. The
    /// user drags the divider between it and the tree to change it.
    details_height: f32,
    /// Frame rate of the render loop, shown in the toolbar.
    fps: FpsMeter,
    /// Aspect ratio of the 3D viewport, kept up to date each frame.
    viewport: Viewport,
}

impl Default for App {
    fn default() -> Self {
        Self {
            path: None,
            file_count: 0,
            parts: Parts::default(),
            model: None,
            decoded: Vec::new(),
            viewer: ViewerScene::default(),
            filter: String::new(),
            renaming: None,
            up: Vec3::Z,
            status: String::from("Drag and drop one or more .jt files, or press Open."),
            lod_status: String::new(),
            show_lod: false,
            tree_width: tree::DEFAULT_WIDTH,
            details_height: details::DEFAULT_HEIGHT,
            fps: FpsMeter::default(),
            viewport: Viewport {
                left: tree::DEFAULT_WIDTH,
                top: TOOLBAR + MARGIN,
                width: 480.0,
                height: 566.0,
                win_w: 800.0,
                win_h: 600.0,
            },
        }
    }
}

/// Frame rate of the render loop, counted over a sliding window.
///
/// kiss3d exposes `Window::render_timings`, but those are the CPU and GPU costs
/// *inside* one frame — never the interval between frames, which is what a frame
/// rate is. So the loop times its own iterations here.
///
/// Counting frames over a window rather than averaging per-frame periods matters
/// for the same reason a hitch is invisible: one frame that took 300 ms while a
/// file decoded would otherwise be reported as 3 fps.
#[derive(Debug, Default)]
struct FpsMeter {
    /// When the previous frame was handed over.
    last: Option<Instant>,
    /// Frames counted since `window_start`.
    frames: u32,
    /// Start of the current window.
    window_start: Option<Instant>,
    /// Reading of the last completed window.
    fps: f32,
}

/// A frame longer than this is a stall, not a slow frame.
const STALLED_FRAME: f32 = 0.25;

impl FpsMeter {
    /// Account for one rendered frame, advancing the window when it closes.
    fn tick(&mut self, now: Instant) {
        self.frames += 1;
        let (Some(last), Some(start)) = (self.last, self.window_start) else {
            self.last = Some(now);
            self.window_start = Some(now);
            return;
        };
        // The first frame after a stall is not evidence about the frame rate:
        // `last` can be seconds old, because the loop was blocked decoding a
        // file or the window was iconified. Restart the window rather than
        // dividing by that gap, which would report a fraction of a frame/s.
        if now > last + Duration::from_secs_f32(STALLED_FRAME) {
            self.window_start = Some(now);
            self.frames = 1;
        } else if now >= start + Duration::from_secs_f32(FPS_WINDOW) {
            let span = now.duration_since(start).as_secs_f32();
            if span > 0.0 {
                // The frame that closes the window is the first of the next one,
                // so the rate is the number of *intervals* in the span. Counting
                // both endpoints would report 62 for a steady 60.
                self.fps = self.frames.saturating_sub(1) as f32 / span;
            }
            self.window_start = Some(now);
            self.frames = 1;
        }
        self.last = Some(now);
    }
}

/// The toolbar reading of a frame rate.
///
/// Zero means "not measured yet" — the first window has not closed at startup —
/// and is shown as a dash, because `0 fps` would read as a frozen view.
fn fps_text(fps: f32) -> String {
    if fps <= 0.0 {
        return "-- fps".to_string();
    }
    format!("{fps:.0} fps")
}

impl App {
    /// Ask where to save the selected part and write it there as a GLB file.
    ///
    /// The outcome goes to the status line of the toolbar.
    fn export_selected(&mut self) {
        let (Some(model), Some(id)) = (self.model.as_ref(), self.viewer.selected()) else {
            return;
        };
        let Some(row) = self.viewer.row(id) else {
            return;
        };
        let (node, name) = (row.node, row.name.clone());

        let mut dialog = rfd::FileDialog::new()
            .set_title("Export part as GLB")
            .add_filter("glTF binary", &["glb"])
            .set_file_name(export::file_name_for(&name));
        if let Some(folder) = self.path.as_deref().and_then(Path::parent) {
            dialog = dialog.set_directory(folder);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        self.status = match export::export_glb(model, node, &path) {
            Ok(triangles) => format!(
                "Exported {name}: {triangles} triangles to {}",
                path.display()
            ),
            Err(err) => format!("Export failed: {err}"),
        };
    }

    /// Open one or more files, asking first what to do with a scene that is
    /// already on screen.
    ///
    /// This is the single entry point for the command line, the toolbar's Open
    /// button and drag and drop, so all three behave the same way:
    ///
    /// * nothing loaded yet: no question, every file goes into one new scene;
    /// * a scene is loaded: a dialog offers *add to the current scene*,
    ///   *open in a new scene* or *cancel*, once for the whole batch.
    fn open_paths(&mut self, paths: Vec<PathBuf>, camera: &mut ViewerCamera) {
        if paths.is_empty() {
            return;
        }
        let mode = if self.model.is_some() {
            match ask_open_mode(paths.len()) {
                Some(mode) => mode,
                // Cancel: leave the scene exactly as it is.
                None => return,
            }
        } else {
            OpenMode::NewScene
        };

        // The first file that opens successfully replaces the old scene in
        // `NewScene` mode; every later one is appended to it. A file that fails
        // to read must not wipe the scene, so the flag is cleared only on success.
        let mut replace = mode == OpenMode::NewScene;
        let mut loaded: Vec<&Path> = Vec::new();
        let mut failures: Vec<String> = Vec::new();
        for path in &paths {
            match self.ingest(path, replace) {
                Ok(()) => {
                    replace = false;
                    loaded.push(path);
                    // An assembly names its parts; look for them next to it and
                    // below it. `parent()` of a bare name is empty, meaning ".".
                    let dir = match path.parent() {
                        Some(dir) if !dir.as_os_str().is_empty() => dir,
                        _ => Path::new("."),
                    };
                    failures.extend(self.resolve_parts(dir));
                }
                Err(message) => failures.push(message),
            }
        }

        if loaded.is_empty() {
            // Nothing could be read; keep the scene and say why.
            if let Some(first) = failures.first() {
                self.status = first.clone();
            }
            return;
        }
        self.rebuild(&loaded, camera);
        if !failures.is_empty() {
            self.status = format!(
                "{} · {} failed: {}",
                self.status,
                failures.len(),
                failures[0]
            );
        }
    }

    /// Read `path` into the neutral model: `replace` starts a new model with it,
    /// otherwise it is appended to the one that is loaded. On an error nothing
    /// changes and the message names the file.
    fn ingest(&mut self, path: &Path, replace: bool) -> Result<(), String> {
        // Keep every level of detail: the viewer selects tiers based on screen
        // size, which requires the coarse tiers to be available.
        let incoming = JtFile::open(path)
            .map(|file| file.to_model_with_all_lods())
            .map_err(|err| format!("{}: {err}", path.display()))?;

        match self.model.as_mut() {
            // Appended without altering the JT transforms or coordinates.
            Some(model) if !replace => {
                model.append(incoming);
                self.file_count += 1;
            }
            _ => {
                self.model = Some(incoming);
                self.file_count = 1;
                // A new scene knows nothing of the parts of the old one.
                self.parts = Parts::default();
            }
        }
        Ok(())
    }

    /// Pull in the part files the assemblies of the scene refer to.
    ///
    /// `dir` is the folder of the file that was just added. It is searched,
    /// subfolders included, for `.jt` files; every unresolved reference of the
    /// model is matched by file name against everything found so far. Each part
    /// is read once and linked below every node that names it. A part can be an
    /// assembly itself, so the loop runs until nothing new is resolved.
    ///
    /// Returns one message per part file that was found but could not be read.
    /// References that match no file stay in the model and are reported by
    /// [`App::rebuild`].
    fn resolve_parts(&mut self, dir: &Path) -> Vec<String> {
        let mut problems = Vec::new();
        if self.parts.scanned.insert(dir.to_path_buf()) {
            for (key, path) in resolve::index_folder(dir) {
                self.parts.index.entry(key).or_insert(path);
            }
        }

        let mut given_up: HashSet<usize> = HashSet::new();
        let mut links = 0usize;
        while let Some(model) = self.model.as_mut() {
            let pending: Vec<(usize, String)> = model
                .external_references()
                .into_iter()
                .filter(|(node, _)| !given_up.contains(node))
                .collect();
            if pending.is_empty() || links >= MAX_PART_LINKS {
                break;
            }
            for (node, name) in pending {
                links += 1;
                let Some(path) = self.parts.index.get(&resolve::key_of(&name)).cloned() else {
                    // Nothing of that name is below the folders searched.
                    given_up.insert(node);
                    continue;
                };
                if self.parts.failed.contains(&path) {
                    given_up.insert(node);
                    continue;
                }
                let roots = match self.parts.loaded.get(&path) {
                    Some(roots) => roots.clone(),
                    None => match JtFile::open(&path).map(|file| file.to_model_with_all_lods()) {
                        Ok(part) => {
                            let roots = model.import_external(part);
                            self.parts.loaded.insert(path.clone(), roots.clone());
                            roots
                        }
                        Err(err) => {
                            problems.push(format!("{}: {err}", path.display()));
                            self.parts.failed.insert(path);
                            given_up.insert(node);
                            continue;
                        }
                    },
                };
                model.link_external(node, &roots);
            }
        }
        problems
    }

    /// Rebuild the kiss3d scene, the outliner and the camera fit from
    /// `self.model`. Called once per open action, however many files it added,
    /// so a batch of ten files decodes the geometry once and not ten times.
    fn rebuild(&mut self, loaded: &[&Path], camera: &mut ViewerCamera) {
        let Some(model) = self.model.as_ref() else {
            return;
        };

        // The combined model keeps the up axis of the first file loaded into it.
        self.up = up_axis_of(model);
        camera.set_up_axis(self.up);

        let decoded = meshes::build(model);
        let nodes = model.nodes.len();
        let meshes = model.meshes.len();

        let mut viewer = ViewerScene::new(model, &decoded);
        viewer
            .root_mut()
            .add_light(Light::directional(Vec3::new(0.35, 0.5, -1.0).normalize()));
        let backdrop = backdrop::Backdrop::new(viewer.root_mut());

        self.path = loaded.last().map(|path| path.to_path_buf());
        self.decoded = decoded;
        self.viewer = viewer;
        self.viewer.collapse_below(TREE_OPEN_LEVEL);
        self.filter.clear();
        self.renaming = None;
        self.show_lod = !self.viewer.lod_groups().is_empty();
        let name_of = |path: &Path| {
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string())
        };
        // Name the file when the scene holds just one, count them otherwise.
        let what = match (self.file_count, loaded.last()) {
            (1, Some(only)) => name_of(only),
            (count, _) => format!("{count} files"),
        };
        self.status = format!("{what} · {nodes} nodes · {meshes} meshes");
        if !self.parts.loaded.is_empty() {
            self.status = format!(
                "{what} + {} part files · {nodes} nodes · {meshes} meshes",
                self.parts.loaded.len()
            );
        }
        // References nobody answered: the assembly names a file that is not in
        // its folder or below it.
        let missing: BTreeSet<String> = model
            .external_references()
            .into_iter()
            .map(|(_, name)| resolve::key_of(&name))
            .collect();
        if !missing.is_empty() {
            let shown: Vec<&str> = missing.iter().take(3).map(String::as_str).collect();
            let more = missing.len() - shown.len();
            self.status = format!(
                "{} · {} part files not found: {}{}",
                self.status,
                missing.len(),
                shown.join(", "),
                if more > 0 {
                    format!(" (+{more} more)")
                } else {
                    String::new()
                }
            );
        }
        self.lod_status = lod_summary(&self.viewer, self.viewer.total_triangle_count());

        camera.set_backdrop(Some(backdrop));
        fit(camera.inner_mut(), &self.viewer, self.viewport, self.up);
    }

    /// Refresh the level-of-detail line of the toolbar.
    fn refresh_lod_status(&mut self) {
        let loaded = self.viewer.total_triangle_count();
        self.lod_status = lod_summary(&self.viewer, loaded);
    }
}

/// What is on screen and what the file declares, e.g.
/// `LOD 1/3 · 486 of 1492 triangles`. The tiers of the samples all have the
/// same depth, so one number pair describes the file; a mixed graph shows the
/// range instead. A file with a single tier per part has nothing to switch, so
/// it only reports what is drawn.
fn lod_summary(viewer: &ViewerScene, loaded: usize) -> String {
    let triangles = viewer.drawn_triangle_count();
    let groups = viewer.lod_groups();
    let Some(deepest) = groups.iter().map(|group| group.tiers.len()).max() else {
        return if triangles == loaded {
            format!("{triangles} triangles")
        } else {
            format!("{triangles} of {loaded} triangles")
        };
    };
    let shallowest = groups
        .iter()
        .map(|group| group.tiers.len())
        .min()
        .unwrap_or(0);
    let depth = if deepest == shallowest {
        deepest.to_string()
    } else {
        format!("{shallowest}..{deepest}")
    };
    let tier = groups.iter().map(|group| group.tier).max().unwrap_or(0) + 1;
    format!("LOD {tier}/{depth} · {triangles} of {loaded} triangles")
}

/// Frame the whole scene: focus on its centre and back off until it fits.
///
/// The projection always spans the **whole window** — kiss3d has no viewport
/// rectangle — so the outliner and toolbar are simply painted over the image.
/// `fit` therefore sizes the model against the free rectangle and pushes the
/// focus point sideways to move the model out from under the outliner.
///
/// The clip planes are re-fitted with the model. Kiss3d 0.47 exposes no setter
/// for them — [`OrbitCamera3d::new_with_frustum`] is the only way in — so the
/// camera is rebuilt from the state just computed and the orbit angles, focus
/// point and zoom limits are carried over.
fn fit(camera: &mut OrbitCamera3d, viewer: &ViewerScene, vp: Viewport, up: Vec3) {
    let Some((min, max)) = viewer.world_bounds_all() else {
        return;
    };
    let center = (min + max) * 0.5;
    let radius = ((max - min).length() * 0.5).max(1.0e-3);

    // The orbit camera clamps `dist` to [min_dist, max_dist], so widen those
    // before moving the camera — a 2 m bracket and a 2 km frame share this code.
    let min_dist = radius * MIN_DIST;
    let max_dist = radius * FAR;
    camera.set_min_dist(min_dist);
    camera.set_max_dist(max_dist);
    camera.set_at(center);

    // `fov` is the vertical angle over the whole window height, so the world
    // half-extent of the free rectangle at distance `d` is
    // `d * tan(fov/2) * vp.height / win_h` vertically and
    // `d * tan(fov/2) * vp.width / win_h` horizontally.
    let tan_v = (camera.fov() * 0.5).tan();
    let limit_v = tan_v * vp.height / vp.win_h;
    let limit_h = tan_v * vp.width / vp.win_h;
    let dist = radius / limit_v.min(limit_h) * 1.10;
    camera.set_dist(dist);

    // The focus point projects to the middle of the *window*; the free area is
    // offset from that, so shift the focus by the same offset in world units.
    let dx = vp.left + vp.width * 0.5 - vp.win_w * 0.5;
    let dy = vp.top + vp.height * 0.5 - vp.win_h * 0.5;
    if dx != 0.0 || dy != 0.0 {
        let per_point = 2.0 * dist * tan_v / vp.win_h;
        let view = camera.view_transform();
        // The view transform maps world → view space, so its inverse rotation
        // gives the world directions of the screen axes.
        let right = view.inverse_transform_vector(Vec3::X);
        let screen_up = view.inverse_transform_vector(Vec3::Y);
        camera.set_at(center - right * (dx * per_point) + screen_up * (dy * per_point));
    }

    // Re-fit the clip planes: the orbit distance is now within a factor of two
    // of the model radius, so the depth range can be too — see [`NEAR`].
    // Kiss3d 0.47 has no setter for them, so the camera is rebuilt and its
    // state carried over.
    let at = camera.at();
    let eye = camera.eye();
    let mut fresh = OrbitCamera3d::new_with_frustum(
        camera.fov(),
        (radius * NEAR).max(1.0e-6),
        dist + radius * FAR,
        eye,
        at,
    );
    // The constructor starts with a +Y up axis and its own zoom limits, and its
    // `look_at` clamps the distance to those; put everything back the way the
    // loaded model and the fit want it. The limits go first because
    // `set_up_axis` re-derives yaw and pitch through `look_at`, which clamps
    // against them.
    fresh.set_min_dist(min_dist);
    fresh.set_max_dist(max_dist);
    fresh.set_up_axis(up);
    fresh.set_at(at);
    fresh.set_dist(dist);
    // A rebuilt camera also resets its mouse bindings to the kiss3d defaults,
    // which pan on the right button — see [`camera::rebind_pan`].
    camera::rebind_pan(&mut fresh);
    *camera = fresh;
}

/// The up direction of the loaded model, `+Z` unless the source says otherwise.
///
/// The neutral model spells the axis out as text (`"+Z"`, `"Y_UP"`, …) and the
/// JT reader leaves it unset for every sample, so `+Z` is the default.
fn up_axis_of(model: &Model) -> Vec3 {
    let axis = model.up_axis.clone().unwrap_or_default();
    if axis.to_ascii_uppercase().contains('Y') {
        Vec3::Y
    } else {
        Vec3::Z
    }
}

/// Aspect ratio of the 3D viewport: the window minus the outliner column and
/// the toolbar strip. kiss3d reports physical pixels, the panel widths are
/// egui points, so the scale factor has to be applied to the former.
#[derive(Clone, Copy, Debug)]
struct Viewport {
    /// Left edge of the free area, in points.
    left: f32,
    /// Top edge of the free area, in points.
    top: f32,
    /// Size of the free area, in points.
    width: f32,
    height: f32,
    /// Size of the whole window, in points.
    win_w: f32,
    win_h: f32,
}

impl Viewport {
    /// The area left over once the toolbar and the outliner are subtracted from
    /// `window`. The toolbar floats [`MARGIN`] points below the top edge, so the
    /// free area starts below that gap as well.
    fn of(window: &Window, tree_width: f32) -> Self {
        let size = window.size();
        let ppp = window.scale_factor() as f32;
        let win_w = size.x as f32 / ppp;
        let win_h = size.y as f32 / ppp;
        Self {
            left: tree_width,
            top: TOOLBAR + MARGIN,
            width: (win_w - tree_width).max(1.0),
            height: (win_h - TOOLBAR - MARGIN).max(1.0),
            win_w,
            win_h,
        }
    }
}

#[kiss3d::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let mut window = Window::new("FerroJT Viewer").await;
    window.set_background_color(Color::new(0.13, 0.14, 0.16, 1.0));
    window.set_ambient(0.35);

    // Placeholder frustum: `fit` rebuilds the camera with planes sized to the
    // model as soon as a file is loaded. The wrapper is what keeps the gradient
    // backdrop locked to the view — see [`ViewerCamera`].
    let mut camera = ViewerCamera::new(OrbitCamera3d::new_with_frustum(
        std::f32::consts::FRAC_PI_4,
        0.1,
        1.0e3,
        Vec3::new(3.0, 3.0, 3.0),
        Vec3::ZERO,
    ));
    camera.set_up_axis(Vec3::Z);
    // Pan on the middle button, so the right one stays free for a context menu.
    camera.rebind_pan();

    // The first `fit` happens inside `load`, so the viewport has to be known
    // before it.
    let mut app = App {
        viewport: Viewport::of(&window, tree::DEFAULT_WIDTH),
        ..App::default()
    };
    // Every file named on the command line goes into one scene; nothing is on
    // screen yet, so there is nothing to ask.
    let startup: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    app.open_paths(startup, &mut camera);

    while window.render_3d(app.viewer.root_mut(), &mut camera).await {
        app.viewport = Viewport::of(&window, app.tree_width);
        app.fps.tick(Instant::now());

        // --- input events -------------------------------------------------
        let mut fit_requested = false;
        let mut click: Option<Vec2> = None;
        {
            let mut events = window.events();
            for event in events.iter() {
                match event.value {
                    WindowEvent::MouseButton(MouseButton::Button1, EventAction::Press, _) => {
                        // The outliner, the toolbar and the trihedron are egui
                        // widgets; while one of them owns the pointer the click
                        // belongs to it, not to the viewport.
                        if !window.is_egui_capturing_mouse() {
                            if let Some((x, y)) = window.cursor_pos() {
                                click = Some(Vec2::new(x as f32, y as f32));
                            }
                        }
                    }
                    WindowEvent::Key(Key::F, EventAction::Press, _)
                        if !window.is_egui_capturing_keyboard() =>
                    {
                        fit_requested = true;
                    }
                    _ => {}
                }
            }
        }

        if let Some(cursor) = click {
            let size = window.size();
            let size = Vec2::new(size.x as f32, size.y as f32);
            let hit = picking::pick(&camera, &app.viewer, cursor, size);
            app.viewer.set_selected(hit);
        }

        // Every dropped file counts. If a scene is already open the user is
        // asked once whether the whole drop is added to it or starts a new one.
        let dropped = window.dropped_files();
        if !dropped.is_empty() {
            app.open_paths(dropped, &mut camera);
        }

        // Pick a tier per part from the area it covers on screen. This runs
        // before the widgets so the toolbar reports what this frame draws.
        let size = window.size();
        lod::select(
            &camera,
            &mut app.viewer,
            Vec2::new(size.x as f32, size.y as f32),
        );
        app.refresh_lod_status();

        // --- egui: toolbar, outliner, trihedron ---------------------------
        let mut commands = Commands::default();
        window.draw_ui(|ctx| {
            let screen = ctx.input(|i| i.raw.screen_rect.unwrap_or_else(|| i.viewport_rect()));
            let style = ctx.style_of(ctx.theme());
            egui::Window::new("ferrojt.toolbar")
                .title_bar(false)
                .fixed_pos(Pos2::new(screen.min.x + MARGIN, screen.min.y + MARGIN))
                .fixed_size(vec2((screen.width() - 2.0 * MARGIN).max(1.0), TOOLBAR))
                .movable(false)
                .resizable(false)
                .collapsible(false)
                .order(Order::Middle)
                .frame(
                    Frame::new()
                        .inner_margin(Margin::symmetric(8, 4))
                        .corner_radius(6.0)
                        .fill(style.visuals.panel_fill)
                        .stroke(Stroke::new(1.0, style.visuals.window_fill)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button("Open").clicked() {
                            commands.open = true;
                        }
                        if ui.button("View All").clicked() {
                            commands.fit = true;
                        }
                        let can_export = app
                            .viewer
                            .selected()
                            .is_some_and(|id| app.viewer.has_geometry(id));
                        if ui
                            .add_enabled(can_export, egui::Button::new("Export GLB"))
                            .on_hover_text(
                                "Click a part in the 3D view or the outliner, \
                                 then save it as a .glb file",
                            )
                            .clicked()
                        {
                            commands.export = true;
                        }
                        if ui.button("Exit").clicked() {
                            commands.exit = true;
                        }
                        if app.show_lod {
                            ui.separator();
                            let mut auto = app.viewer.auto_lod();
                            if ui
                                .checkbox(&mut auto, "LOD by screen size")
                                .on_hover_text(
                                    "Choose the level of detail of each \
                                                 part from the area it covers",
                                )
                                .clicked()
                            {
                                app.viewer.set_auto_lod(auto);
                                commands.lod = true;
                            }
                        }
                        ui.separator();
                        // The status text must give way to the frame rate and the
                        // About button instead of pushing them off the right end
                        // of the bar, so the labels get a box of what is left
                        // after an allowance for both and truncate inside it.
                        let room = (ui.available_width() - ABOUT_RESERVE - FPS_RESERVE).max(0.0);
                        let height = ui.spacing().interact_size.y;
                        ui.allocate_ui_with_layout(
                            vec2(room, height),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.add(
                                    Label::new(RichText::new(&app.lod_status).weak()).truncate(),
                                );
                                ui.separator();
                                ui.add(Label::new(RichText::new(&app.status).weak()).truncate());
                            },
                        );
                        // Frame rate and About share the right end: the reverse
                        // layout consumes whatever the labels left over, so both
                        // stay right-justified at any bar width. The number is
                        // monospaced so it does not jitter as the digits change.
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .button("About")
                                .on_hover_text("Open the FerroJT project page")
                                .clicked()
                            {
                                commands.about = true;
                            }
                            ui.separator();
                            let fps = fps_text(app.fps.fps);
                            ui.add(Label::new(RichText::new(fps).weak().monospace()).truncate())
                                .on_hover_text("Frames rendered per second by the viewer");
                        });
                    });
                });

            let outliner = outliner_rect(screen, app.tree_width);
            tree::show(
                ctx,
                &mut app.viewer,
                tree_rect(outliner, app.details_height),
                &mut app.filter,
                &mut app.renaming,
            );
            details::show(
                ctx,
                app.model.as_ref(),
                &app.viewer,
                details_rect(outliner, app.details_height),
            );

            if let Some(width) = outliner_resize(ctx, screen, outliner, app.tree_width) {
                app.tree_width = width;
                // The free rectangle changed shape, so re-frame the model.
                commands.fit = true;
            }
            if let Some(height) = outliner_split(ctx, outliner, app.details_height) {
                app.details_height = height;
            }

            let up = app.up;
            trihedron::show(
                ctx,
                &mut camera,
                up,
                Pos2::new(outliner.max.x + 14.0, outliner.min.y + 14.0),
            );
        });

        // --- window actions, now that `draw_ui` has released the window ----
        if commands.fit || fit_requested {
            let up = app.up;
            // `fit` replaces the camera outright, so it needs the orbit camera
            // itself rather than the wrapper around it.
            fit(camera.inner_mut(), &app.viewer, app.viewport, up);
        }
        if commands.lod {
            // Turning the selection off restores the finest tier everywhere.
            app.refresh_lod_status();
        }
        if commands.open {
            if let Some(paths) = pick_files() {
                app.open_paths(paths, &mut camera);
            }
        }
        if commands.export {
            app.export_selected();
        }
        if commands.exit {
            window.close();
        }
        if commands.about {
            open_project_page(&mut app.status);
        }
    }
}

/// Open the project page in the user's browser.
///
/// egui's own `Context::open_url` is not an option: it only appends an
/// `OpenUrl` command to egui's output, and kiss3d 0.47 never reads egui's
/// command list, so the click would silently do nothing.
fn open_project_page(status: &mut String) {
    if let Err(err) = webbrowser::open(PROJECT_URL) {
        *status = format!("{PROJECT_URL}: {err}");
    }
}

/// The outliner column: the left edge of the window to the divider, below the
/// toolbar and its margin, down to the bottom edge.
fn outliner_rect(screen: Rect, width: f32) -> Rect {
    Rect::from_min_max(
        Pos2::new(screen.min.x, screen.min.y + TOOLBAR + MARGIN),
        Pos2::new(screen.min.x + width, screen.max.y),
    )
}

/// The tree half of the outliner column: everything above the detail pane.
///
/// The column is split rather than stacked by egui because each half is its own
/// [`egui::Window`] with its own title bar and scroll area, and a window has to
/// be placed from a rect — the same reason the column itself is placed from
/// [`outliner_rect`].
fn tree_rect(outliner: Rect, details_height: f32) -> Rect {
    let split = split_y(outliner, details_height);
    Rect::from_min_max(outliner.min, Pos2::new(outliner.max.x, split))
}

/// The detail half of the outliner column: everything below the tree.
fn details_rect(outliner: Rect, details_height: f32) -> Rect {
    let split = split_y(outliner, details_height);
    Rect::from_min_max(Pos2::new(outliner.min.x, split), outliner.max)
}

/// Where the divider sits: `details_height` points above the bottom edge, never
/// above the top of the column.
fn split_y(outliner: Rect, details_height: f32) -> f32 {
    (outliner.max.y - details_height).max(outliner.min.y)
}

/// The divider between the tree and the detail pane, and what dragging it does.
///
/// The same construction as [`outliner_resize`] turned a quarter turn: an
/// [`egui::Area`] pinned to a strip that spans the width of the column, with
/// `Ui::set_min_size` keeping it from collapsing to its (empty) contents, in
/// [`Order::Foreground`] so it draws over both panels.
///
/// Returns the new height of the detail pane when the divider moved, `None`
/// otherwise. Dragging it does **not** ask for a re-fit: the split happens
/// inside the outliner column, so the free rectangle the camera is framed
/// against is unchanged — unlike [`outliner_resize`], which changes its width.
fn outliner_split(ctx: &egui::Context, outliner: Rect, height: f32) -> Option<f32> {
    let id = Id::new("ferrojt.outliner.split");
    let split = split_y(outliner, height);
    let strip = Rect::from_min_max(
        Pos2::new(outliner.min.x, split - DIVIDER_GRAB),
        Pos2::new(outliner.max.x, split + DIVIDER_GRAB),
    );
    let response = egui::Area::new(id)
        .fixed_pos(strip.min)
        .default_size(strip.size())
        .sense(Sense::drag())
        .order(Order::Foreground)
        .show(ctx, |ui| {
            ui.set_min_size(strip.size());
        })
        .response;

    if response.hovered() || response.dragged() {
        ctx.set_cursor_icon(CursorIcon::ResizeVertical);
    }

    let style = ctx.style_of(ctx.theme());
    let color = if response.dragged() {
        style.visuals.widgets.active.fg_stroke.color
    } else if response.hovered() {
        style.visuals.widgets.hovered.fg_stroke.color
    } else {
        style.visuals.widgets.noninteractive.bg_stroke.color
    };
    ctx.layer_painter(LayerId::new(Order::Foreground, id))
        .hline(outliner.x_range(), split, Stroke::new(1.0, color));

    if !response.dragged() {
        return None;
    }
    // Dragging up grows the detail pane, so the pointer delta is subtracted. The
    // pane may never be shorter than a few readable rows nor taller than most of
    // the column, or there is no tree left to pick a row with.
    let tallest = (outliner.height() * MAX_DETAILS_SHARE).max(MIN_DETAILS_HEIGHT);
    let next = (height - response.drag_delta().y).clamp(MIN_DETAILS_HEIGHT, tallest);
    (next != height).then_some(next)
}

/// The divider between the outliner and the viewport, and what dragging it does.
///
/// Returns the new column width when the divider moved, `None` otherwise.
///
/// The handle is an [`egui::Area`] rather than a widget because it has to span
/// the whole height of the window without taking part in the outliner's layout,
/// and it is drawn in [`Order::Foreground`] so it sits above both panels. Its
/// closure is not empty for a reason: an area sizes itself to its contents, so
/// an empty one collapses to a point after its first frame and the handle stops
/// responding — `set_min_size` is what pins it to the strip. An area can only
/// grow that `Ui`, which starts as a zero-size point at the area's top-left
/// corner, so the size stays exact.
///
/// Side effect worth knowing: while the pointer is on this strip egui owns the
/// mouse, and kiss3d then drops the events that would otherwise orbit the camera
/// (`events.rs` consults `is_egui_capturing_mouse`). Dragging the divider
/// therefore does not also spin the model.
fn outliner_resize(ctx: &egui::Context, screen: Rect, outliner: Rect, width: f32) -> Option<f32> {
    let id = Id::new("ferrojt.outliner.resize");
    let strip = Rect::from_min_max(
        Pos2::new(outliner.max.x - DIVIDER_GRAB, outliner.min.y),
        Pos2::new(outliner.max.x + DIVIDER_GRAB, screen.max.y),
    );
    let response = egui::Area::new(id)
        .fixed_pos(strip.min)
        .default_size(strip.size())
        .sense(Sense::drag())
        .order(Order::Foreground)
        .show(ctx, |ui| {
            ui.set_min_size(strip.size());
        })
        .response;

    if response.hovered() || response.dragged() {
        ctx.set_cursor_icon(CursorIcon::ResizeHorizontal);
    }

    // The divider is otherwise invisible — the outliner's own frame already
    // draws its border — so it is re-drawn here and brightened while it can be
    // grabbed, which is what makes the handle discoverable at all.
    let style = ctx.style_of(ctx.theme());
    let color = if response.dragged() {
        style.visuals.widgets.active.fg_stroke.color
    } else if response.hovered() {
        style.visuals.widgets.hovered.fg_stroke.color
    } else {
        style.visuals.widgets.noninteractive.bg_stroke.color
    };
    ctx.layer_painter(LayerId::new(Order::Foreground, id))
        .vline(outliner.max.x, outliner.y_range(), Stroke::new(1.0, color));

    if !response.dragged() {
        return None;
    }
    // The column may never be narrower than its own controls nor wider than most
    // of the window, so the viewport always keeps a usable share.
    let widest = (screen.width() * MAX_TREE_SHARE).max(MIN_TREE_WIDTH);
    let next = (width + response.drag_delta().x).clamp(MIN_TREE_WIDTH, widest);
    (next != width).then_some(next)
}

/// Native file dialog for the toolbar button; several files can be selected.
fn pick_files() -> Option<Vec<PathBuf>> {
    rfd::FileDialog::new()
        .set_title("Open JT files")
        .add_filter("JT", &["jt"])
        .pick_files()
}

/// Ask what to do with the scene that is already open.
///
/// The three standard buttons are used on purpose: custom button labels only
/// work on Windows when rfd is built with its `common-controls-v6` feature, so
/// the text says what each standard button does. `None` means cancel.
fn ask_open_mode(count: usize) -> Option<OpenMode> {
    let these = if count == 1 {
        "this file".to_string()
    } else {
        format!("these {count} files")
    };
    let answer = MessageDialog::new()
        .set_level(MessageLevel::Info)
        .set_title("A scene is already open")
        .set_description(format!(
            "Where should {these} go?\n\n\
             Yes - add to the current scene\n\
             No - open in a new scene (the current scene is closed)\n\
             Cancel - do nothing"
        ))
        .set_buttons(MessageButtons::YesNoCancel)
        .show();
    match answer {
        MessageDialogResult::Yes => Some(OpenMode::AddToScene),
        MessageDialogResult::No => Some(OpenMode::NewScene),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn screen() -> Rect {
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1000.0, 700.0))
    }

    #[test]
    fn the_outliner_column_starts_below_the_toolbar() {
        let rect = outliner_rect(screen(), 320.0);
        assert_eq!(rect.min, Pos2::new(0.0, TOOLBAR + MARGIN));
        assert_eq!(rect.max.x, 320.0);
        assert_eq!(rect.max.y, 700.0);
    }

    #[test]
    fn the_detail_pane_sits_below_the_tree_without_a_gap() {
        let outliner = outliner_rect(screen(), 320.0);
        let tree = tree_rect(outliner, 210.0);
        let details = details_rect(outliner, 210.0);

        // The two halves tile the column: they meet on one line and together are
        // exactly the column, so no panel floats and none is clipped.
        assert_eq!(tree.max.y, details.min.y);
        assert_eq!(tree.min, outliner.min);
        assert_eq!(details.max, outliner.max);
        assert_eq!(tree.max.x, outliner.max.x);
        assert_eq!(details.min.x, outliner.min.x);
        assert_eq!(details.height(), 210.0);
    }

    #[test]
    fn a_details_height_beyond_the_column_leaves_the_tree_nothing() {
        // The clamp keeps the split inside the column: a huge pane cannot push
        // the tree off the top of the window, it simply empties it.
        let outliner = outliner_rect(screen(), 320.0);
        assert_eq!(split_y(outliner, 10_000.0), outliner.min.y);
        assert!(tree_rect(outliner, 10_000.0).height() <= 0.0);
    }

    /// Drives the divider with synthetic pointer events — the same events the
    /// window forwards — and returns the width after the drag.
    ///
    /// The pointer goes down on `grab`, moves to `to` in small steps (a drag is
    /// accumulated from the per-frame pointer delta, so one big jump would be
    /// clamped away), and is released. `start` is the width before the drag.
    fn dragged_width(grab: f32, to: f32, start: f32) -> f32 {
        let ctx = egui::Context::default();
        let screen = screen();
        let mut width = start;
        let mut frame = |events: Vec<egui::Event>| {
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                focused: true,
                ..Default::default()
            };
            let output = ctx.run_ui(input, |ui| {
                let outliner = outliner_rect(screen, width);
                if let Some(next) = outliner_resize(ui.ctx(), screen, outliner, width) {
                    width = next;
                }
            });
            output.drop_without_applying_deltas();
        };

        // Hit testing uses the widget rects of the *previous* pass, and an area
        // is not interactable during its first (sizing) pass — so two frames go
        // by before a press can land on the handle. Warm it up.
        for _ in 0..2 {
            frame(vec![egui::Event::PointerMoved(Pos2::new(grab, 400.0))]);
        }

        let steps = 20;
        for step in 0..=steps {
            let x = grab + (to - grab) * (step as f32 / steps as f32);
            let at = Pos2::new(x, 400.0);
            let mut events = vec![egui::Event::PointerMoved(at)];
            if step == 0 {
                events.push(egui::Event::PointerButton {
                    pos: at,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: Default::default(),
                });
            }
            frame(events);
        }
        // The release goes in a frame of its own: egui clears `dragged` as soon
        // as it sees the button go up, so a move bundled with the release is not
        // counted as a drag delta.
        frame(vec![egui::Event::PointerButton {
            pos: Pos2::new(to, 400.0),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: Default::default(),
        }]);
        width
    }

    #[test]
    fn dragging_the_divider_moves_it_by_the_pointer() {
        // Grabbed at the divider (x = 320) and pulled 100 points right.
        let got = dragged_width(320.0, 420.0, 320.0);
        assert!((got - 420.0).abs() < 1.0, "got {got}");
    }

    #[test]
    fn the_divider_stops_at_its_clamps() {
        // Never narrower than the controls need, never wider than most of the
        // window — the viewport has to keep a usable share.
        assert_eq!(dragged_width(320.0, 0.0, 320.0), MIN_TREE_WIDTH);
        assert_eq!(
            dragged_width(320.0, 999.0, 320.0),
            screen().width() * MAX_TREE_SHARE
        );
    }

    /// Drives the horizontal divider the way [`dragged_width`] drives the
    /// vertical one, and returns the height of the detail pane afterwards. The
    /// pointer starts on the divider itself.
    fn dragged_height(grab: f32, to: f32, start: f32) -> f32 {
        let ctx = egui::Context::default();
        let screen = screen();
        let outliner = outliner_rect(screen, 320.0);
        let mut height = start;
        let mut frame = |events: Vec<egui::Event>| {
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                focused: true,
                ..Default::default()
            };
            let output = ctx.run_ui(input, |ui| {
                if let Some(next) = outliner_split(ui.ctx(), outliner, height) {
                    height = next;
                }
            });
            output.drop_without_applying_deltas();
        };

        // Two warm-up frames before the press, for the same reason as the
        // vertical divider: hit testing uses the rects of the previous pass.
        for _ in 0..2 {
            frame(vec![egui::Event::PointerMoved(Pos2::new(160.0, grab))]);
        }

        let steps = 20;
        for step in 0..=steps {
            let y = grab + (to - grab) * (step as f32 / steps as f32);
            let at = Pos2::new(160.0, y);
            let mut events = vec![egui::Event::PointerMoved(at)];
            if step == 0 {
                events.push(egui::Event::PointerButton {
                    pos: at,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: Default::default(),
                });
            }
            frame(events);
        }
        frame(vec![egui::Event::PointerButton {
            pos: Pos2::new(160.0, to),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: Default::default(),
        }]);
        height
    }

    #[test]
    fn dragging_the_split_up_grows_the_detail_pane() {
        let outliner = outliner_rect(screen(), 320.0);
        let start = 210.0;
        let grab = split_y(outliner, start);
        // Pulled 100 points up: the detail pane takes the space the tree lost.
        let up = dragged_height(grab, grab - 100.0, start);
        assert!((up - 310.0).abs() < 1.0, "got {up}");
        // And pushed back down again.
        let down = dragged_height(grab, grab + 60.0, start);
        assert!((down - 150.0).abs() < 1.0, "got {down}");
    }

    #[test]
    fn the_split_stops_at_its_clamps() {
        let outliner = outliner_rect(screen(), 320.0);
        let start = 210.0;
        let grab = split_y(outliner, start);
        // Never shorter than a title bar and a few rows, never so tall that no
        // tree is left to pick a row in.
        assert_eq!(
            dragged_height(grab, outliner.max.y, start),
            MIN_DETAILS_HEIGHT
        );
        assert_eq!(
            dragged_height(grab, outliner.min.y, start),
            outliner.height() * MAX_DETAILS_SHARE
        );
    }

    /// Feeds a meter `frames` ticks spaced `step` apart and returns the last
    /// reading. A synthetic clock keeps the expectation exact: the meter only
    /// ever compares instants, it never sleeps.
    fn meter_reading(frames: u32, step: Duration) -> f32 {
        let base = Instant::now();
        let mut meter = FpsMeter::default();
        for frame in 0..frames {
            meter.tick(base + step * frame);
        }
        meter.fps
    }

    #[test]
    fn the_frame_rate_is_counted_over_a_window() {
        // 60 fps: 100 frames a sixtieth of a second apart. The window closes
        // every half second, so the reading is frames-per-window over that span
        // rather than an average of per-frame periods.
        let got = meter_reading(100, Duration::from_secs_f32(1.0 / 60.0));
        assert!((got - 60.0).abs() < 1.0, "got {got}");
    }

    #[test]
    fn a_stall_does_not_read_as_a_collapse() {
        let base = Instant::now();
        let step = Duration::from_secs_f32(1.0 / 60.0);
        let mut meter = FpsMeter::default();
        for frame in 0..40 {
            meter.tick(base + step * frame);
        }
        let steady = meter.fps;
        // The window was iconified, or a file was decoding: three seconds with
        // no frame at all. The next frame must not report a third of a frame per
        // second, which is what dividing by that gap would give.
        for frame in 0..40 {
            meter.tick(base + Duration::from_secs(3) + step * frame);
        }
        assert!(steady > 55.0, "steady reading {steady}");
        assert!(meter.fps > 55.0, "after the stall: {}", meter.fps);
    }

    #[test]
    fn an_unmeasured_frame_rate_is_a_dash() {
        assert_eq!(fps_text(0.0), "-- fps");
        assert_eq!(fps_text(59.6), "60 fps");
        assert_eq!(fps_text(144.4), "144 fps");
    }

    /// Where the sample part files of the NIST test suite live.
    fn nist_sample(name: &str) -> Option<PathBuf> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/ExampleFiles/NIST")
            .join(name);
        // A checkout without Git LFS holds a small pointer text instead of the
        // file; there is nothing to read then and the test has nothing to say.
        let head = std::fs::read(&path).ok()?;
        (!head.starts_with(b"version https://git-lfs")).then_some(path)
    }

    /// A node of an assembly that stands for a part kept in a file of its own.
    fn placeholder(file: &str) -> ferrojt::model::Node {
        ferrojt::model::Node {
            kind: Some("Partition".to_owned()),
            extras: Some(serde_json::json!({ ferrojt::model::EXTERNAL_FILE_KEY: file })),
            ..ferrojt::model::Node::default()
        }
    }

    #[test]
    fn the_parts_of_an_assembly_are_found_in_a_children_folder() {
        let (Some(cover), Some(plate)) = (
            nist_sample("nist-mtc-cover.jt"),
            nist_sample("nist-mtc-plate.jt"),
        ) else {
            return;
        };
        // Parent/assy.jt (not needed: the model is built by hand below) and
        // Parent/Children/<parts>, the layout of the report that asked for this.
        let parent = std::env::temp_dir().join(format!("ferrojt-assembly-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&parent);
        let children = parent.join("Children");
        std::fs::create_dir_all(&children).unwrap();
        std::fs::copy(&cover, children.join("nist-mtc-cover.jt")).unwrap();
        std::fs::copy(&plate, children.join("nist-mtc-plate.jt")).unwrap();

        let cover_meshes = JtFile::open(&cover)
            .unwrap()
            .to_model_with_all_lods()
            .meshes
            .len();
        let plate_meshes = JtFile::open(&plate)
            .unwrap()
            .to_model_with_all_lods()
            .meshes
            .len();

        // The assembly names its parts the way the exporting machine knew them:
        // a Windows path, another case, a relative path, one part used twice,
        // and one part that is not on disk at all.
        let mut assembly = Model::new();
        let names = [
            r"C:\export\parts\NIST-MTC-Cover.JT",
            "./Children/nist-mtc-plate.jt",
            "nist-mtc-plate.jt",
            "no-such-part.jt",
        ];
        let nodes: Vec<usize> = names
            .iter()
            .map(|name| assembly.push_node(placeholder(name)))
            .collect();
        let root = assembly.push_node(ferrojt::model::Node {
            children: nodes.clone(),
            ..ferrojt::model::Node::default()
        });
        assembly.default_scene_mut().roots.push(root);

        let mut app = App {
            model: Some(assembly),
            ..App::default()
        };
        let problems = app.resolve_parts(&parent);
        let _ = std::fs::remove_dir_all(&parent);

        assert!(problems.is_empty(), "{problems:?}");
        let model = app.model.as_ref().unwrap();

        // Only the part that is not on disk is still unresolved.
        assert_eq!(
            model.external_references(),
            vec![(nodes[3], "no-such-part.jt".to_owned())]
        );
        // Each part file was read once, however often the assembly names it.
        assert_eq!(app.parts.loaded.len(), 2);
        assert_eq!(model.meshes.len(), cover_meshes + plate_meshes);
        // Both uses of the plate share one subtree.
        assert_eq!(
            model.nodes[nodes[1]].children,
            model.nodes[nodes[2]].children
        );
        assert_eq!(model.nodes[nodes[0]].children.len(), 1);
        // The parts are reached through the assembly, not as scenes of their own.
        assert_eq!(model.scenes.len(), 1);
    }
}
