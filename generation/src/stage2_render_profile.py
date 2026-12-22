
def workshop023_profile():
    """Return the corrected Workshop023 PathTracing profile as a fresh dict."""
    return dict(renderer='PathTracing', samples_per_pixel_per_frame=16,
                denoiser=True, anti_aliasing=2)


def native_app_options(settings):
    """Build SimulationApp options, preserving existing explicit overrides."""
    defaults=workshop023_profile()
    renderer=settings.get('renderer',defaults['renderer'])
    options=dict(headless=True,renderer=renderer,multi_gpu=False,
                 anti_aliasing=settings.get('anti_aliasing',defaults['anti_aliasing']))
    if renderer=='PathTracing':
        options.update(samples_per_pixel_per_frame=settings.get('samples_per_pixel_per_frame',defaults['samples_per_pixel_per_frame']),
                       denoiser=settings.get('denoiser',defaults['denoiser']))
    return options


def effective_capture_settings():
    """Read current renderer settings at native capture without changing them.

    These are runtime readbacks, not a claim about every frame or visual
    quality. Missing keys are retained as null rather than guessed.
    """
    paths={'renderer':'/rtx/rendermode','anti_aliasing':'/rtx/post/aa/op',
           'samples_per_pixel_per_frame':'/rtx/pathtracing/spp',
           'total_samples_per_pixel':'/rtx/pathtracing/totalSpp',
           'clamp_samples_per_pixel':'/rtx/pathtracing/clampSpp',
           'denoiser':'/rtx/pathtracing/optixDenoiser/enabled'}
    values={};errors={}
    try:
        import carb.settings
        settings=carb.settings.get_settings()
        for key,path in paths.items():
            try:
                value=settings.get(path)
                values[key]=value if value is None or isinstance(value,(str,int,float,bool)) else str(value)
            except Exception as error:
                values[key]=None;errors[key]=f'{type(error).__name__}: {error}'
    except Exception as error:
        values={key:None for key in paths};errors['settings']=f'{type(error).__name__}: {error}'
    return dict(source='Carb settings read after native stage load at camera capture initialization',
        settings_paths=paths,values=values,read_errors=errors,
        scope='One live readback; not per-frame verification or visual approval')
