package br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
public class ApplicationInformationService {

	@Autowired
	private ApplicationInformationRepository applicationInformationRepository;

	@Autowired
	private ApplicationProperties applicationProperties;

	@Transactional(readOnly = true)
	public ApplicationInformation getApplicationInformation() {
		String applicationName = this.applicationProperties.application().metadata().name();
		return this.applicationInformationRepository.findByApplicationName(applicationName)
				.orElseThrow(() -> new IllegalStateException(
						"Application information with name " + applicationName + " was not found"
				));
	}
}
