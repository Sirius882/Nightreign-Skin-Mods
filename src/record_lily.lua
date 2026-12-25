-- OBS portable session. Local one-shot record signals, no network access.
obs = obslua
base = script_path()
function signal(name, line)
    local f = io.open(base..name, "w")
    if f then f:write(line.."\n"); f:close() end
end
function timer_stop()
    obs.timer_remove(timer_stop)
    if obs.obs_frontend_recording_active() then obs.obs_frontend_recording_stop() end
end
function on_event(event)
    if event == obs.OBS_FRONTEND_EVENT_RECORDING_STARTED then
        signal("started", tostring(os.time()))
        obs.timer_add(timer_stop, 22500)
    elseif event == obs.OBS_FRONTEND_EVENT_RECORDING_STOPPED then
        obs.timer_remove(timer_stop)
        signal("stopped", tostring(os.time()))
    end
end
function check()
    local f = io.open(base.."request", "r")
    if not f then return end
    local command = f:read("*l"); f:close()
    os.remove(base.."request")
    if command == "start" and not obs.obs_frontend_recording_active() then
        local source = obs.obs_get_source_by_name("LilyDisplay")
        if not source then signal("failed","missing source"); return end
        local w = obs.obs_source_get_width(source)
        local h = obs.obs_source_get_height(source)
        obs.obs_source_release(source)
        if w<1280 or h<720 then signal("failed","unavailable display"); return end
        signal("size", w.."x"..h)
        obs.obs_frontend_recording_start()
    elseif command == "stop" then
        timer_stop()
    end
end
function script_load(settings)
    obs.obs_frontend_add_event_callback(on_event)
    obs.timer_add(check,150)
    signal("ready", tostring(os.time()))
end
function script_unload()
    obs.timer_remove(check)
    obs.timer_remove(timer_stop)
    obs.obs_frontend_remove_event_callback(on_event)
end
