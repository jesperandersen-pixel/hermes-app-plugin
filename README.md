# App plugin for Hermes Agent

Makes a Hermes Agent reachable from the Orbit phone app. The app becomes a
channel like Telegram: messages in, streamed replies, files, and what the
agent sends on its own. Each Hermes is its own entrance: the phone connects
straight to it through a WireGuard tunnel that leads to this plugin and
nothing else.

## Install

```
hermes plugins install jesperandersen-pixel/hermes-app-plugin --enable --yes-deps
hermes app setup
```

`hermes app setup` picks free ports, finds the address phones dial, writes
the settings to the Hermes `.env` and fetches the tunnel program for the
machine (checked against the checksum in `tunnel.json`). It then says what is
left:

1. Open the UDP port it names from the internet to the machine. In Docker the
   container must publish it too.
2. Restart the gateway.
3. `hermes app pair --name <agent name>` shows a QR code. Scan it in the app.
   The code works once, for ten minutes; it is a secret until then.

Use `hermes --profile <name>` in front of the commands for a profile.
`hermes app setup --endpoint <host>` sets the address when the machine sits
behind a router, and `--port` picks the UDP port.

## Update and remove

```
hermes plugins update app
hermes plugins remove app
```

Removing leaves the app's data (`app/` and `app-vpn/` in the Hermes home).

## Settings

All are written by `hermes app setup`; change them in `.env`.

| Name | Meaning |
|---|---|
| `APP_PORT` | The channel's HTTP port on loopback |
| `APP_API_PORT` | The app API's port on loopback, reached through the tunnel |
| `APP_VPN_PORT` | The UDP port the tunnel listens on |
| `APP_VPN_ENDPOINT` | `host:port` phones dial |
| `APP_VPN_BINARY` | Your own build of the tunnel program, instead of the fetched one |
| `APP_PUSH_RELAY_URL`, `APP_PUSH_RELAY_KEY` | A push relay, for notifications |

## License

MIT, see `LICENSE`. The tunnel program in the releases is built with
[wireguard-go](https://git.zx2c4.com/wireguard-go/) (MIT) and gVisor's
network stack (Apache 2.0).
