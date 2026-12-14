plugins { id("com.android.application") }
android { namespace = "com.amerhwitat.nlp.mobile"; compileSdk = 36; defaultConfig { applicationId = "com.amerhwitat.nlp.mobile"; minSdk = 26; targetSdk = 36; versionCode = 1; versionName = "0.1.0" }; buildTypes { release { isMinifyEnabled = false } } }
kotlin { jvmToolchain(17) }
