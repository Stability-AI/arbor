# Blender Bridge

This release ships the Blender addon and the matching warm bridge server directly in the repository.

Download and install:

- Stable install zip: [arbor_blender_bridge.zip](arbor_blender_bridge.zip)
- Versioned install zip: [arbor_blender_bridge-0.2.0.zip](arbor_blender_bridge-0.2.0.zip)
- Add-on source: [arbor_blender_bridge/](arbor_blender_bridge/)

Install in Blender:

1. Open `Edit > Preferences > Add-ons`.
2. Click `Install...`.
3. Select `tools/blender_addons/arbor_blender_bridge.zip`.
4. Enable `Arbor Blender Bridge`.

Start the bridge server from the same release checkout:

```bash
arbor-bridge-server --host 127.0.0.1 --port 8765
```

Or, without installing console scripts:

```bash
./scripts/start_blender_bridge.sh --host 127.0.0.1 --port 8765
```

Blender workflow:

1. Assign selected meshes to `Hull`, `Avoidance`, `Touchable`, or `None`.
2. Enter the prompt, title, base seed, and number of variants.
3. Use `Check Server` to verify the bridge is reachable.
4. Submit the job.
5. Completed variants are downloaded and auto-imported into a dedicated collection.

Notes:

- The public Arbor-MB release requires at least one Hull object in every request.
- Export uses evaluated meshes and current object transforms, but does not overwrite the Blender scene.
- Bridge outputs are written under `outputs/blender_bridge/` inside the release checkout.
