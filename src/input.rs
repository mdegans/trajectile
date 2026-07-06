use crate::time::Instant;

use winit::event::{DeviceId, Touch};

use crate::app;

/// The maximum length of a click in number of points. If the mouse is not moved
/// more than this number of events in between press and release, it's
/// considered a click.
const CLICK_MAX_LEN: usize = 20;

/// The minimum velocity in pixels per second to be considered a flick. A flick
/// is more than `CLICK_MAX_LEN` points with a velocity greater than this.
const FLICK_MIN_VELOCITY: f64 = 100000.0;

/// Detect a click, flick, or drag and drop from a stroke. This always returns
/// an [`AppEvent`].
pub(crate) fn detect_click_flick_drag_drop<T>(
    device_id: DeviceId,
    stroke: Vec<(Instant, Touch)>,
) -> app::CrateEvent<T> {
    log::info!("Stroke with {} elements detected.", stroke.len());

    let is_click = stroke.len() < CLICK_MAX_LEN;

    if is_click {
        return app::CrateEvent::Click {
            device_id: device_id.clone(),
            // The initial position of the stroke
            // is the position of the click.
            position: stroke[0].1.location,
        };
    } else {
        // Stroke has length. Does it have velocity at the end?
        // We only consider the last 5 points of the stroke, since
        // if it's not a click, we have at least 5 points.
        let last = stroke.last().unwrap();
        let fifth_to_last = stroke.get(stroke.len() - CLICK_MAX_LEN).unwrap();
        let duration = last.0.duration_since(fifth_to_last.0);

        let pps_x = (last.1.location.x - fifth_to_last.1.location.x)
            / duration.as_secs_f64();
        let pps_y = (last.1.location.y - fifth_to_last.1.location.y)
            / duration.as_secs_f64();

        let d = (pps_x * pps_x + pps_y * pps_y).sqrt();
        let v = d / duration.as_secs_f64();
        log::info!("Stroke velocity: {:?}", v);
        if v > FLICK_MIN_VELOCITY {
            return app::CrateEvent::Flick {
                device_id: device_id.clone(),
                // So, in the event of a flick of high velocity, the last
                // location isn't accurate, so we use the second to last if it
                // exists, and it must because if we're here, we have at least 5
                // points.
                //
                // This is a cheap heuristic and probably won't work as well on
                // all devices since the lag won't be the same anywhere.
                position: stroke[stroke.len() - 2].1.location,
                x_pps: pps_x,
                y_pps: pps_y,
            };
        } else {
            return app::CrateEvent::DragDrop {
                device_id: device_id.clone(),
                from: stroke[0].1.location,
                // unwrap can never panic here because if we have reached this
                // point we have at least CLICK_MAX_LEN points which is more
                // than 1. TODO: static assert that CLICK_MAX_LEN is more than
                // 1.
                to: stroke.last().unwrap().1.location,
            };
        }
    }
}
