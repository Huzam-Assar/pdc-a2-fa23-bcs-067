#!/bin/bash
# EC2 user-data (Ubuntu 24.04, m7i-flex.large / 8 GB, 30 GB gp3)
# Installs Docker, Jenkins (+ plugins, security, the freestyle job) and the Kaggle CLI.
# GitHub user: Huzam-Assar
set -eux
GITHUB_USER="Huzam-Assar"
REPO="pdc-a2-fa23-bcs-067"
exec > /var/log/pdc-bootstrap.log 2>&1

rm -f /etc/apt/sources.list.d/jenkins.list; apt-get update
apt-get install -y ca-certificates curl gnupg git python3 python3-venv python3-pip fontconfig openjdk-21-jre-headless docker.io
systemctl enable --now docker
swapon --show | grep -q swapfile || { fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile && echo '/swapfile none swap sw 0 0' >> /etc/fstab; }

# Kaggle CLI in a venv usable by jenkins + ubuntu
python3 -m venv /opt/kaggle-venv && /opt/kaggle-venv/bin/pip install -q kaggle six
ln -sf /opt/kaggle-venv/bin/kaggle /usr/local/bin/kaggle

# Jenkins
curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key -o /usr/share/keyrings/jenkins-keyring.asc
echo "deb [signed-by=/usr/share/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" > /etc/apt/sources.list.d/jenkins.list
apt-get update && apt-get install -y jenkins
systemctl stop jenkins
usermod -aG docker jenkins
usermod -aG docker ubuntu

JH=/var/lib/jenkins
mkdir -p /etc/systemd/system/jenkins.service.d
cat > /etc/systemd/system/jenkins.service.d/override.conf <<'X'
[Service]
Environment="JAVA_OPTS=-Djava.awt.headless=true -Djenkins.install.runSetupWizard=false"
X

# plugins
curl -fsSL -o /opt/jpm.jar https://github.com/jenkinsci/plugin-installation-manager-tool/releases/download/2.13.2/jenkins-plugin-manager-2.13.2.jar
java -jar /opt/jpm.jar --war /usr/share/java/jenkins.war --plugin-download-directory $JH/plugins \
  --plugins git github credentials credentials-binding plain-credentials timestamper

# admin user + "Logged-in users can do anything" + anonymous read
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
PUBIP=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/public-ipv4)
echo "$PUBIP" > $JH/public-ip.txt
openssl rand -base64 12 | tr -d '/+=' > $JH/admin-password.txt
mkdir -p $JH/init.groovy.d
cat > $JH/init.groovy.d/security.groovy <<'X'
import jenkins.model.*
import hudson.security.*
def j = Jenkins.get()
def realm = new HudsonPrivateSecurityRealm(false)
def pw = new File("/var/lib/jenkins/admin-password.txt").text.trim()
if (realm.getUser("admin") == null) realm.createAccount("admin", pw)
j.setSecurityRealm(realm)
def s = new FullControlOnceLoggedInAuthorizationStrategy()
s.setAllowAnonymousRead(true)
j.setAuthorizationStrategy(s)
try {
  def ip = new File("/var/lib/jenkins/public-ip.txt").text.trim()
  JenkinsLocationConfiguration.get().setUrl("http://" + ip + ":8080/")
} catch (e) { println "could not set Jenkins URL: " + e }
j.save()
X

# freestyle job
mkdir -p $JH/jobs/$REPO
cat > $JH/jobs/$REPO/config.xml <<X
<?xml version='1.1' encoding='UTF-8'?>
<project>
  <description>PDC A2 FA23-BCS-067: retrain on Kaggle (T4 x2) + gated redeploy on every push</description>
  <keepDependencies>false</keepDependencies>
  <properties>
    <com.coravy.hudson.plugins.github.GithubProjectProperty plugin="github">
      <projectUrl>https://github.com/${GITHUB_USER}/${REPO}/</projectUrl>
    </com.coravy.hudson.plugins.github.GithubProjectProperty>
  </properties>
  <scm class="hudson.plugins.git.GitSCM" plugin="git">
    <configVersion>2</configVersion>
    <userRemoteConfigs><hudson.plugins.git.UserRemoteConfig><url>https://github.com/${GITHUB_USER}/${REPO}.git</url></hudson.plugins.git.UserRemoteConfig></userRemoteConfigs>
    <branches><hudson.plugins.git.BranchSpec><name>*/main</name></hudson.plugins.git.BranchSpec></branches>
    <doGenerateSubmoduleConfigurations>false</doGenerateSubmoduleConfigurations>
    <submoduleCfg class="empty-list"/>
    <extensions/>
  </scm>
  <canRoam>true</canRoam>
  <disabled>false</disabled>
  <triggers>
    <com.cloudbees.jenkins.GitHubPushTrigger plugin="github"><spec></spec></com.cloudbees.jenkins.GitHubPushTrigger>
  </triggers>
  <concurrentBuild>false</concurrentBuild>
  <builders>
    <hudson.tasks.Shell>
      <command>bash jenkins/build.sh</command>
    </hudson.tasks.Shell>
  </builders>
  <publishers/>
  <buildWrappers>
    <org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper plugin="credentials-binding">
      <bindings>
        <org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>
          <credentialsId>kaggle-api</credentialsId>
          <usernameVariable>KAGGLE_USERNAME</usernameVariable>
          <passwordVariable>KAGGLE_KEY</passwordVariable>
        </org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>
        <org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>
          <credentialsId>dockerhub</credentialsId>
          <usernameVariable>DOCKER_USER</usernameVariable>
          <passwordVariable>DOCKER_TOKEN</passwordVariable>
        </org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>
      </bindings>
    </org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper>
    <hudson.plugins.timestamper.TimestamperBuildWrapper plugin="timestamper"/>
  </buildWrappers>
</project>
X
chown -R jenkins:jenkins $JH
systemctl daemon-reload
systemctl enable --now jenkins

# clone repo for the first (Part-I) run
sudo -u ubuntu git clone https://github.com/${GITHUB_USER}/${REPO}.git /home/ubuntu/${REPO} || true
echo "BOOTSTRAP DONE" 
