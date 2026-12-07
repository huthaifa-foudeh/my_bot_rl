#!/data/data/com.termux/files/usr/bin/sh
# Start phone_brain.py on the USB-OTG link from Termux. UNTESTED on a phone.
#
#   termux-usb -l                                         # find the ESP32, e.g. /dev/bus/usb/001/002
#   GOAL_X=3 GOAL_Y=0 termux-usb -r -e ./run_usb.sh /dev/bus/usb/001/002
#
# termux-usb opens the device (after Android's permission dialog, -r) and runs this script with the open file
# descriptor as the last argument (or in $TERMUX_USB_FD when called with -E). phone_brain.py accepts both.
# A wrapper script avoids quoting problems with a multi-word -e command.
cd "$(dirname "$0")" || exit 1
exec python phone_brain.py --link usb --goal "${GOAL_X:-3}" "${GOAL_Y:-0}" ${BRAIN_ARGS:-} "$@"
