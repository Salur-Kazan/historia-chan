[app]
title = Historia-chan
package.name = historiachan
package.domain = com.historia
source.dir = .
source.include_exts = py, png, jpg, kv, atlas, qml, js, txt, json, pem
version = 0.1
requirements = python3,shiboken6,PySide6
orientation = portrait
osx.kivy_version = 2.2.0
fullscreen = 0
android.archs = arm64-v8a
android.allow_backup = True
ios.kivy_ios_url = https://github.com/kivy/kivy-ios
ios.kivy_ios_branch = master
ios.ios_deploy_url = https://github.com/phonegap/ios-deploy
ios.ios_deploy_branch = 1.12.2
ios.codesign.allowed = false
android.ndk_path = /home/SalurKazan/Android/ndk/android-ndk-r28c
android.sdk_path = /home/SalurKazan/Android/sdk
android.api = 35
android.minapi = 28
android.ndk_api = 28
android.no-byte-compile-python = True
p4a.bootstrap = qt
p4a.local_recipes = /home/SalurKazan/Android/work/historiachan/deployment/recipes
p4a.branch = master
p4a.commit = 58d21141f17c889bf8585f5665921d72028f8831
android.permissions = android.permission.INTERNET, android.permission.WRITE_EXTERNAL_STORAGE
android.add_jars = /home/SalurKazan/Android/work/historiachan/deployment/jar/PySide6/jar/Qt6Android.jar,/home/SalurKazan/Android/work/historiachan/deployment/jar/PySide6/jar/Qt6AndroidBindings.jar
p4a.extra_args = --qt-libs=Core,Gui,Widgets --load-local-libs=plugins_platforms_qtforandroid --init-classes=
icon.filename = /home/SalurKazan/Android/work/historiachan/icon.png
source.exclude_dirs = .buildozer, __pycache__, bin, deployment, dist

[buildozer]
log_level = 2
warn_on_root = 1
bin_dir = /home/SalurKazan/Android/work/historiachan

