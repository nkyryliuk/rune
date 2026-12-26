//! `Image::hold`: warmed images stay on the graphics device until the hold is dropped, however
//! many bytes they take and however long it is until they are drawn.

use std::sync::Arc;
use std::time::Duration;

use super::image_upload_offthread_tests::lock_gpu_image_test_exclusive;
use crate::render::{Gpu, OFFSCREEN_FORMAT, Offscreen, Renderer};
use crate::{Env, Image, ImageCache, ImageHold, Runtime, el, row};

/// 2048 × 2048 RGBA with its smaller copies is 22 MB, so ten are far more than the 96 MB that
/// may stay resident without being drawn, of which they fill four.
const SIDE: u32 = 2048;
const COUNT: usize = 10;
const FIT: usize = 4;

fn color(i: usize) -> [u8; 4] {
    [20 * i as u8 + 30, 200 - 15 * i as u8, 90, 255]
}

fn images(cache: &ImageCache) -> Vec<Image> {
    let images: Vec<Image> = (0..COUNT).map(|i| cache.rgba(SIDE, SIDE, color(i).repeat((SIDE * SIDE) as usize))).collect();
    for image in &images {
        assert_eq!(image.wait(), Ok([SIDE, SIDE]));
    }
    images
}

fn wait_until(mut done: impl FnMut() -> bool) -> bool {
    let start = crate::time::now();
    while !done() {
        if start.elapsed() >= Duration::from_secs(20) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

fn resident(images: &[Image], key: u64) -> usize {
    images.iter().filter(|image| image.is_resident_on(key)).count()
}

/// Warms one at a time, so that each has been on the device before the next one comes.
fn warm_in_turn(images: &[Image], key: u64) {
    for image in images {
        image.warm();
        assert!(wait_until(|| image.is_resident_on(key)), "a warmed image must become resident");
    }
}

fn hold_all(images: &[Image]) -> Vec<ImageHold> {
    let holds: Vec<ImageHold> = images.iter().map(Image::hold).collect();
    assert!(wait_until(|| holds.iter().filter(|hold| !hold.is_resident()).count() == 0), "held images must all become resident at once");
    holds
}

/// What a resting renderer does after a while.
fn rest(renderer: &mut Renderer, rt: &Runtime<Vec<Image>>) {
    std::thread::sleep(Duration::from_millis(2100));
    let _ = renderer.give_back(false, &mut Default::default(), &rt.images);
}

fn view(images: Vec<Image>) -> Runtime<Vec<Image>> {
    Runtime::new(
        images,
        |images, _| row().size(640.0, 64.0).children(images.iter().map(|image| el().size(64.0, 64.0).pixels(image.pixels()))),
        (640.0, 64.0),
        Env::new(true, 1.0),
    )
}

#[test]
fn held_images_beyond_the_budget_are_all_there_in_the_first_frame() {
    let _serial = lock_gpu_image_test_exclusive();
    let Some(gpu) = Gpu::test_headless() else { return };
    let key = gpu.device_key().as_u64();
    let cache = ImageCache::new(Arc::new(|| {}));
    let images = images(&cache);
    let holds = hold_all(&images);
    assert_eq!(resident(&images, key), COUNT);

    let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    renderer.attach_gpu(&gpu);
    // Longer than an image that is neither drawn nor held is kept.
    let mut rt = view(images.clone());
    rt.images.set_gpu_device_key(Some(key));
    rest(&mut renderer, &rt);
    assert_eq!(resident(&images, key), COUNT, "resting must not let go of held images");

    let target = Offscreen::with_format(&gpu.device, 640, 64, OFFSCREEN_FORMAT);
    let _reset = rune_render_core::take_image_upload_thread_counters();
    rt.frame(0.0);
    renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target, &mut rt);
    let counters = rune_render_core::take_image_upload_thread_counters();
    assert_eq!((counters.textures_created, counters.texture_writes), (0, 0));
    assert_eq!(counters.textures_adopted, COUNT as u64);

    let out = target.read(&gpu.device);
    for i in 0..COUNT {
        let at = (32 * 640 + i * 64 + 32) * 4;
        for (got, want) in out[at..at + 4].iter().zip(color(i)) {
            assert!(got.abs_diff(want) <= 2, "image {i} is missing: {:?}", &out[at..at + 4]);
        }
    }
    drop(holds);
    // Drawn, so they stay without a hold.
    assert_eq!(resident(&images, key), COUNT);
}

#[test]
fn what_is_let_go_counts_against_the_budget_again() {
    let _serial = lock_gpu_image_test_exclusive();
    let Some(gpu) = Gpu::test_headless() else { return };
    let key = gpu.device_key().as_u64();
    let cache = ImageCache::new(Arc::new(|| {}));
    let images = images(&cache);
    let mut holds = hold_all(&images);

    let second = images[0].hold();
    drop(holds.remove(0));
    let kept = holds.split_off(holds.len() - 6);
    drop(holds);
    // Six held by `kept` and one by `second`: more than fits, and all of it stays.
    assert!(second.is_resident() && kept.iter().all(ImageHold::is_resident));
    assert_eq!(resident(&images, key), 7, "what nothing holds must go at once");

    drop(kept);
    drop(second);
    assert_eq!(resident(&images, key), FIT, "what is let go counts again, at once");
}

#[test]
fn without_a_hold_warming_keeps_the_budget() {
    let _serial = lock_gpu_image_test_exclusive();
    let Some(gpu) = Gpu::test_headless() else { return };
    let key = gpu.device_key().as_u64();
    let cache = ImageCache::new(Arc::new(|| {}));
    let images = images(&cache);
    warm_in_turn(&images, key);
    assert!(wait_until(|| resident(&images, key) == FIT));
    assert_eq!(resident(&images[COUNT - FIT..], key), FIT, "the last ones warmed stay");

    let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    renderer.attach_gpu(&gpu);
    let rt = view(Vec::new());
    rest(&mut renderer, &rt);
    assert_eq!(resident(&images, key), 0, "and go when they stay undrawn");
}

#[test]
fn a_hold_brings_an_image_to_every_device_and_ends_with_the_device() {
    let _serial = lock_gpu_image_test_exclusive();
    let Some(first) = Gpu::test_headless() else { return };
    let cache = ImageCache::new(Arc::new(|| {}));
    let image = cache.rgba(64, 64, color(1).repeat(64 * 64));
    assert_eq!(image.wait(), Ok([64, 64]));
    warm_in_turn(std::slice::from_ref(&image), first.device_key().as_u64());
    let hold = image.hold();
    assert!(wait_until(|| hold.is_resident()));

    // One that comes later has it once somebody asks, though another device has had it all along.
    let Some(second) = Gpu::test_headless() else { return };
    let key = second.device_key().as_u64();
    assert!(image.is_resident() && !image.is_resident_on(key));
    assert!(wait_until(|| hold.is_resident() && image.is_resident_on(key)));
    // The same when the hold is new.
    let Some(third) = Gpu::test_headless() else { return };
    let late = image.hold();
    assert!(wait_until(|| image.is_resident_on(third.device_key().as_u64())));

    // Asked device by device, as other tests running now have devices of their own.
    let keys = [&first, &second, &third].map(|gpu| gpu.device_key().as_u64());
    drop((first, second, third));
    assert!(keys.iter().all(|key| !image.is_resident_on(*key)), "a hold must not keep the texture of a device that is gone");
    drop((hold, late));
}

/// Distinct small images, in a view where each is on screen.
fn many(cache: &ImageCache, n: usize) -> (Vec<Image>, Runtime<Vec<Image>>) {
    let images: Vec<Image> = (0..n).map(|i| cache.rgba(8, 8, [(i % 251) as u8, (i / 251) as u8, 7, 255].repeat(64))).collect();
    for image in &images {
        assert_eq!(image.wait(), Ok([8, 8]));
    }
    let rt = Runtime::new(
        images.clone(),
        |images, _| row().size(1200.0, 2.0).children(images.iter().map(|image| el().size(2.0, 2.0).pixels(image.pixels()))),
        (1200.0, 2.0),
        Env::new(true, 1.0),
    );
    (images, rt)
}

#[test]
fn dropping_many_holds_does_not_pass_over_the_list_for_each() {
    const MANY: usize = 300;
    let _serial = lock_gpu_image_test_exclusive();
    let Some(gpu) = Gpu::test_headless() else { return };
    let key = gpu.device_key().as_u64();
    let cache = ImageCache::new(Arc::new(|| {}));
    let (images, mut rt) = many(&cache, MANY);
    let holds = hold_all(&images);
    rune_render_core::set_resident_budget_for_test(key, 1000, u64::MAX);
    let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    renderer.attach_gpu(&gpu);
    rt.images.set_gpu_device_key(Some(key));
    let target = Offscreen::with_format(&gpu.device, 1200, 2, OFFSCREEN_FORMAT);
    rt.frame(0.0);
    renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target, &mut rt);

    // On screen: nothing can be let go, so there is nothing to look for.
    let before = rune_render_core::unpin_visits_for_test(key);
    drop(holds);
    assert_eq!(rune_render_core::unpin_visits_for_test(key) - before, 0);
    rune_render_core::set_resident_budget_for_test(key, 0, 0);
    assert_eq!(resident(&images, key), MANY, "what is on screen stays by itself");

    // Off screen: let go together, in one pass.
    drop(rt);
    rune_render_core::set_resident_budget_for_test(key, 1000, u64::MAX);
    let holds = hold_all(&images);
    let before = rune_render_core::unpin_visits_for_test(key);
    ImageHold::release(holds);
    let visits = rune_render_core::unpin_visits_for_test(key) - before;
    assert!(visits > 0 && visits <= MANY as u64, "one pass, not one for each: {visits}");

    // And gone at once where they do not fit.
    let holds = hold_all(&images);
    rune_render_core::set_resident_budget_for_test(key, 5, u64::MAX);
    assert_eq!(resident(&images, key), MANY);
    ImageHold::release(holds);
    assert_eq!(resident(&images, key), 5);
}

#[test]
fn holds_dropped_on_another_thread_while_uploading_leave_the_budget_whole() {
    let _serial = lock_gpu_image_test_exclusive();
    let Some(gpu) = Gpu::test_headless() else { return };
    let key = gpu.device_key().as_u64();
    let cache = ImageCache::new(Arc::new(|| {}));
    let images = images(&cache);
    for _ in 0..5 {
        let kept = images[0].hold();
        let holds: Vec<ImageHold> = images.iter().map(Image::hold).collect();
        std::thread::spawn(move || holds.into_iter().for_each(drop)).join().expect("dropping must not panic");
        assert!(wait_until(|| kept.is_resident()));
        // Whatever was still on its way comes, and pushes out what nothing holds.
        assert!(wait_until(|| resident(&images, key) <= FIT), "{} stay, {FIT} fit", resident(&images, key));
        assert!(kept.is_resident());
    }
}

#[test]
fn held_images_come_to_the_device_that_replaces_one() {
    let _serial = lock_gpu_image_test_exclusive();
    let Some(old) = Gpu::test_headless() else { return };
    let gone = old.device_key().as_u64();
    let cache = ImageCache::new(Arc::new(|| {}));
    let images = images(&cache);
    let holds = hold_all(&images);
    drop(old);
    assert_eq!(resident(&images, gone), 0);

    let Some(new) = Gpu::test_headless() else { return };
    let key = new.device_key().as_u64();
    assert!(wait_until(|| holds.iter().filter(|hold| !hold.is_resident()).count() == 0));
    assert_eq!(resident(&images, key), COUNT);
    drop(holds);
    assert_eq!(resident(&images, key), FIT);
}
