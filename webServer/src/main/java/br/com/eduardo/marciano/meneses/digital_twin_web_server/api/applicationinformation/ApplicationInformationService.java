package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
public class ApplicationInformationService {

	@Autowired
	private ApplicationInformationRepository applicationInformationRepository;

	@Transactional(readOnly = true)
	public ApplicationInformation getApplicationInformation() {
		return this.applicationInformationRepository.findApplicationInformation().orElse(null);
    }
}
