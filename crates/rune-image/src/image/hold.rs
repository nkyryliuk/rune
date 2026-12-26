//! Keeping warmed images on the graphics device until they are drawn.

use super::Image;
use crate::gpu_upload::state_epoch;

/// Keeps an [`Image`]'s texture on the graphics device while it lives. See [`Image::hold`].
#[must_use = "the image is let go when the hold is dropped"]
pub struct ImageHold(Image);

impl ImageHold {
    /// Whether every live device has the image, so that whichever one draws the next frame can
    /// bind it. Also asks for the upload on a device that lacks it, such as one created after the
    /// hold.
    ///
    /// Returns `false` without a device, while decoding or uploading, and for what
    /// [`Image::warm`] never uploads (animations and failed decodes), so bound the wait.
    pub fn is_resident(&self) -> bool {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            self.upload();
            let state = &self.0.0;
            let devices = crate::gpu_upload::live_uploaders(None, state_epoch(state));
            !devices.is_empty() && devices.iter().all(|device| state.gpu.is_resident_on(device.device_key()))
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            self.0.is_resident()
        }
    }

    /// Queues the upload for each device that neither has the image nor is getting it.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn upload(&self) {
        if self.0.0.decoded.get().is_some() {
            let _queued = crate::gpu_upload::dispatch_gpu_upload(&self.0.0, None);
        }
    }
}

impl Drop for ImageHold {
    fn drop(&mut self) {
        let state = &self.0.0;
        let epoch = state_epoch(state);
        for device in state.gpu.release_hold() {
            // What a drawn image goes through when it leaves the screen: it counts as just used,
            // and the device lets go of what is over its budget.
            crate::gpu_upload::notify_slots_unpinned(device, epoch, std::slice::from_ref(&state.gpu));
        }
    }
}

impl Image {
    /// [`Self::warm`], and keeps the texture until the returned hold is dropped, on every device.
    ///
    /// Without a hold, a warmed image that is not drawn goes after a while, or as soon as more are
    /// warmed than the device keeps undrawn, so an app cannot warm a whole view of large images
    /// and then show it complete. A hold has no limit of its own: bound what you hold, counting
    /// about `width * height * 4 * 4 / 3` bytes an image on each device.
    ///
    /// Drop holds once the images have been drawn, not while building the view that draws them: a
    /// drawn image stays by itself while it is on screen, an undrawn one may go at once.
    ///
    /// Under [`crate::ImageCache::set_gpu_budget`] the budget alone decides, and a hold only warms.
    pub fn hold(&self) -> ImageHold {
        self.0.gpu.add_hold();
        self.warm();
        let hold = ImageHold(self.clone());
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        hold.upload();
        hold
    }
}
