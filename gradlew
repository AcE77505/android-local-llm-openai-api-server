#!/bin/sh
# Gradle wrapper 启动脚本
# 上游仓库只提交了 gradle/wrapper/gradle-wrapper.properties，
# 缺少 gradle-wrapper.jar 与 gradlew，这里补上脚本；
# 若 jar 不存在则回退到系统 gradle（CI 中 setup-gradle 会提供）。
APP_HOME=$( cd -P "${0%/*}" > /dev/null && printf '%s\n' "$PWD" ) || exit
JAR="$APP_HOME/gradle/wrapper/gradle-wrapper.jar"

if [ -f "$JAR" ]; then
    exec java -Xmx64m -Xms64m -classpath "$JAR" \
        -Dorg.gradle.appname=gradlew \
        org.gradle.wrapper.GradleWrapperMain "$@"
fi

if command -v gradle >/dev/null 2>&1; then
    exec gradle "$@"
fi

echo "ERROR: 既没有 gradle-wrapper.jar 也没有系统 gradle" 1>&2
echo "请运行 gradle wrapper 生成，或安装 Gradle" 1>&2
exit 1
