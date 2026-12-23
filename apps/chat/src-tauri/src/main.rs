// Both development and portable UI builds should open a GUI, not an extra console.
#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

fn main() {
    llava_chat_lib::run();
}
