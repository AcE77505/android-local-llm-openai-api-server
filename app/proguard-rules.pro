# Add project specific ProGuard rules here.
# Keep native methods of the JNI bridge.
-keepclasseswithmembernames class com.aibendi.llm.core.inference.LlamaBridge {
    native <methods>;
}

# kotlinx.serialization
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.**
-keepclassmembers class com.aibendi.llm.** {
    *** Companion;
}
-keepclasseswithmembers class com.aibendi.llm.** {
    kotlinx.serialization.KSerializer serializer(...);
}
