# Flash-Next over twee nodes als systemd-service

c4140 (rank 0, regisseur) en c4130-2 (rank 1, `10.77.77.2`). Vervang `<user>` door de gebruiker op rank 1.

| Bestand | Node | Doel |
|---|---|---|
| `fnpp2-node` | beide, `/usr/local/sbin` | start de 1Cat-container; instellingen optioneel in `/etc/fnpp2/env` (`LEN`, `MTP`, `SEQS`, `UTIL`) |
| `fnpp2-supervisor` | rank 0 | wacht op beide nodes, start samen, bewaakt, herstart samen; stopt bij 85 °C |
| `fnpp2.service` | rank 0 | systemd-unit (`systemctl enable --now fnpp2`) |
| `fnpp2-peer` | rank 1 | forced command voor de SSH-sleutel van rank 0 |

**Sleutel:** maak op rank 0 `/etc/fnpp2/peer_ed25519` (root), zet de host key van rank 1 in `/etc/fnpp2/known_hosts`, en
voeg op rank 1 aan `authorized_keys` toe:
`from="10.77.77.1",restrict,command="/usr/local/sbin/fnpp2-peer" <publieke sleutel>`.
De gebruiker op rank 1 heeft sudo zonder wachtwoord nodig.

Gemeten: gereed na 278–294 s; herstel na het doden van rank 1: 6,5 min. Reboot getest (28-11-2026): rank 1 gereed na 7,5 min (1×),
rank 0 na 9 min 42–44 s (2×). Op een Dell C4140 kan de onboard X710 bij het afsluiten een kernel panic geven (i40e en
de ACPI S5-stap bij reboot); hier opgelost door de ongebruikte X710-poorten bij het opstarten uit Linux te verwijderen.
