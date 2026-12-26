//! Keeping warmed images on the graphics device until they are drawn.

use std::sync::Arc;

use super::Image;
use crate::gpu_upload::{GpuResidentSlot, state_epoch};

/// Keeps an [`Image`]'s texture on the graphics device while it lives. See [`Image::hold`].
#[must_use = "the image is let go when the hold is dropped"]
pub struct ImageHold {
    image: Image,
    /// `false` once [`ImageHold::release`] has ended the hold.
    held: bool,
}

impl std::fmt::Debug for ImageHold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageHold").field("image", &self.image).finish()
    }
}

impl ImageHold {
    /// Whether every live device has the image, so that whichever one draws the next frame can
    /// bind it. Also asks for the upload on each device that lacks it.
    ///
    /// Returns `false` without a device and while decoding or uploading. It stays `false`, so
    /// bound the wait:
    ///
    /// - for what [`Image::warm`] never uploads: animations and failed decodes,
    /// - while any live device cannot take the image,
    /// - on the web,
    /// - under [`crate::ImageCache::set_gpu_budget`], for images of 64 px or less on both sides.
    ///
    /// In some of these cases each call queues another attempt.
    pub fn is_resident(&self) -> bool {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            self.upload();
            let state = &self.image.0;
            let devices = crate::gpu_upload::live_uploaders(None, state_epoch(state));
            !devices.is_empty() && devices.iter().all(|device| state.gpu.is_resident_on(device.device_key()))
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            self.image.is_resident()
        }
    }

    /// Drops many holds, refreshing and trimming each device's list of textures once for all of them.
    ///
    /// Dropping a hold of an image that is on screen costs nothing further. Each other one looks
    /// through the list by itself, so hundreds of single drops add up to milliseconds.
    pub fn release(holds: impl IntoIterator<Item = ImageHold>) {
        let mut released: Vec<(u64, u64, Vec<Arc<GpuResidentSlot>>)> = Vec::new();
        for mut hold in holds {
            hold.held = false;
            let state = &hold.image.0;
            let epoch = state_epoch(state);
            for device in state.gpu.release_hold() {
                match released.iter_mut().find(|(d, e, _)| (*d, *e) == (device, epoch)) {
                    Some((_, _, slots)) => slots.push(Arc::clone(&state.gpu)),
                    None => released.push((device, epoch, vec![Arc::clone(&state.gpu)])),
                }
            }
        }
        for (device, epoch, slots) in released {
            crate::gpu_upload::notify_slots_unpinned(device, epoch, &slots);
        }
    }

    /// Queues the upload for each device that neither has the image nor is getting it.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn upload(&self) {
        if self.image.0.decoded.get().is_some() {
            let _queued = crate::gpu_upload::dispatch_gpu_upload(&self.image.0, None);
        }
    }
}

impl Drop for ImageHold {
    fn drop(&mut self) {
        if !self.held {
            return;
        }
        let state = &self.image.0;
        let epoch = state_epoch(state);
        for device in state.gpu.release_hold() {
            // What a drawn image goes through when it leaves the screen: it counts as just used,
            // and the device lets go of what is over its budget.
            crate::gpu_upload::notify_slots_unpinned(device, epoch, std::slice::from_ref(&state.gpu));
        }
    }
}

impl Image {
    /// [`Self::warm`], and keeps the texture until the returned hold is dropped, on every device
    /// that is live now or has been asked for since.
    ///
    /// Without a hold, a warmed image that is not drawn goes after a while, or as soon as more are
    /// warmed than the device keeps undrawn, so an app cannot warm a whole view of large images
    /// and then show it complete. A hold has no limit of its own: bound what you hold, counting
    /// about `width * height * 4 * 4 / 3` bytes an image on each device.
    ///
    /// The device keeps the image through a hold. One created or recovered later gets it only when
    /// [`ImageHold::is_resident`] is asked or the image is drawn. The decoded pixels stay in main
    /// memory as well, unless the image is [`crate::ImageLimits::with_gpu_only`].
    ///
    /// Drop holds once the images have been drawn, not while building the view that draws them: a
    /// drawn image stays by itself while it is on screen, an undrawn one may go at once. In the
    /// update that first shows them, ask with `Tx::after_presented` to be told, and drop them
    /// there. Its outcome can be `Discarded`, when the window is hidden or its surface lost, and
    /// an image outside the visible area is not drawn even in a presented frame: keep the hold in
    /// both cases if the image must still be there later.
    ///
    /// Under [`crate::ImageCache::set_gpu_budget`] the budget alone decides, and a hold only warms.
    pub fn hold(&self) -> ImageHold {
        self.0.gpu.add_hold();
        self.warm();
        let hold = ImageHold { image: self.clone(), held: true };
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        hold.upload();
        hold
    }
}
