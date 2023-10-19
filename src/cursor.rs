use bitflags::bitflags;

use winit::{
    dpi::LogicalPosition,
    event::{ElementState, MouseButton, WindowEvent},
};

bitflags! {
    /// Mouse buttons.
    #[derive(Debug, PartialEq)]
    pub struct MouseButtonBits: u16 {
        /// Left mouse button.
        const LEFT = 0b0000_0000_0000_0001;
        /// Right mouse button.
        const RIGHT = 0b0000_0000_0000_0010;
        /// Middle mouse button.
        const MIDDLE = 0b0000_0000_0000_0100;
        /// (usually) Back mouse button.
        const OTHER_4 = 0b0000_0000_0000_1000;
        /// (usuallt) Forward mouse button.
        const OTHER_5 = 0b0000_0000_0001_0000;
        const OTHER_6 = 0b0000_0000_0010_0000;
        const OTHER_7 = 0b0000_0000_0100_0000;
        const OTHER_8 = 0b0000_0000_1000_0000;
        const OTHER_9 = 0b0000_0001_0000_0000;
        const OTHER_10 = 0b0000_0010_0000_0000;
        const OTHER_11 = 0b0000_0100_0000_0000;
        const OTHER_12 = 0b0000_1000_0000_0000;
        const OTHER_13 = 0b0001_0000_0000_0000;
        const OTHER_14 = 0b0010_0000_0000_0000;
        const OTHER_15 = 0b0100_0000_0000_0000;
        const OTHER_16 = 0b1000_0000_0000_0000;
    }
}

impl From<MouseButton> for MouseButtonBits {
    /// Convert a [`MouseButton`] to a [`MouseButtonBits`].
    ///
    /// # Panics
    ///
    /// Panics if the [`MouseButton`] is not one of the supported buttons.
    fn from(button: MouseButton) -> Self {
        match button {
            MouseButton::Left => MouseButtonBits::LEFT,
            MouseButton::Right => MouseButtonBits::RIGHT,
            MouseButton::Middle => MouseButtonBits::MIDDLE,
            MouseButton::Other(4) => MouseButtonBits::OTHER_4,
            MouseButton::Other(5) => MouseButtonBits::OTHER_5,
            MouseButton::Other(6) => MouseButtonBits::OTHER_6,
            MouseButton::Other(7) => MouseButtonBits::OTHER_7,
            MouseButton::Other(8) => MouseButtonBits::OTHER_8,
            MouseButton::Other(9) => MouseButtonBits::OTHER_9,
            MouseButton::Other(10) => MouseButtonBits::OTHER_10,
            MouseButton::Other(11) => MouseButtonBits::OTHER_11,
            MouseButton::Other(12) => MouseButtonBits::OTHER_12,
            MouseButton::Other(13) => MouseButtonBits::OTHER_13,
            MouseButton::Other(14) => MouseButtonBits::OTHER_14,
            MouseButton::Other(15) => MouseButtonBits::OTHER_15,
            MouseButton::Other(16) => MouseButtonBits::OTHER_16,
            _ => unreachable!(),
        }
    }
}

pub struct Cursor {
    /// The position of the cursor. This is stored as a u64 where the upper 32
    /// bits are the x position and the lower 32 bits are the y position (when
    /// converted to f32). Updates to this are atomic.
    position: std::sync::atomic::AtomicU64,
    buttons: std::sync::atomic::AtomicU16,
}

impl Default for Cursor {
    fn default() -> Self {
        Self {
            position: std::sync::atomic::AtomicU64::new(0),
            buttons: std::sync::atomic::AtomicU16::new(0),
        }
    }
}

impl Cursor {
    pub fn update_position(&mut self, position: LogicalPosition<f32>) {
        let position: u64 = ((position.x as u64) << 32) | (position.y as u64);
        self.position
            .store(position, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn position(&self) -> LogicalPosition<f32> {
        let position = self.position.load(std::sync::atomic::Ordering::Relaxed);

        LogicalPosition::new(
            (position >> 32) as f32,
            (position & 0x00000000ffffffff) as f32,
        )
    }

    pub fn update_buttons(&mut self, event: WindowEvent) {
        let (button, state) = match event {
            WindowEvent::MouseInput { state, button, .. } => {
                let button = MouseButtonBits::from(button);
                (button, state)
            }
            _ => return,
        };

        match state {
            ElementState::Pressed => {
                self.buttons.fetch_or(
                    button.bits(),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            ElementState::Released => {
                self.buttons.fetch_and(
                    !button.bits(),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        }
    }

    pub fn buttons(&self) -> MouseButtonBits {
        let buttons = self.buttons.load(std::sync::atomic::Ordering::Relaxed);
        // from_bits can never panic since every bit is valid
        MouseButtonBits::from_bits(buttons).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::event::{DeviceId, WindowEvent};

    #[test]
    fn test_update_position() {
        let mut cursor = Cursor::default();
        cursor.update_position(LogicalPosition::new(1.0, 2.0));
        assert_eq!(cursor.position(), LogicalPosition::new(1.0, 2.0));
        cursor.update_position(LogicalPosition::new(3.0, 4.0));
        assert_eq!(cursor.position(), LogicalPosition::new(3.0, 4.0));
    }

    #[test]
    fn test_update_buttons() {
        let mut cursor = Cursor::default();
        cursor.update_buttons(WindowEvent::MouseInput {
            state: ElementState::Pressed,
            button: MouseButton::Left,
            modifiers: Default::default(),
            // safety: We're not using the device id for anything other than to
            // compare it to itself, so it doesn't matter what it is, so this
            // is safe. "The only guarantee made about the return value of this
            // function is that it will always be equal to itself and to future
            // values returned by this function."
            device_id: unsafe { DeviceId::dummy() },
        });
        assert_eq!(cursor.buttons(), MouseButtonBits::LEFT);
        cursor.update_buttons(WindowEvent::MouseInput {
            state: ElementState::Pressed,
            button: MouseButton::Right,
            modifiers: Default::default(),
            device_id: unsafe { DeviceId::dummy() },
        });
        assert_eq!(
            cursor.buttons(),
            MouseButtonBits::LEFT | MouseButtonBits::RIGHT
        );
        cursor.update_buttons(WindowEvent::MouseInput {
            state: ElementState::Released,
            button: MouseButton::Left,
            modifiers: Default::default(),
            device_id: unsafe { DeviceId::dummy() },
        });
        assert_eq!(cursor.buttons(), MouseButtonBits::RIGHT);
        cursor.update_buttons(WindowEvent::MouseInput {
            state: ElementState::Released,
            button: MouseButton::Right,
            modifiers: Default::default(),
            device_id: unsafe { DeviceId::dummy() },
        });
        assert_eq!(cursor.buttons(), MouseButtonBits::empty());
    }
}
